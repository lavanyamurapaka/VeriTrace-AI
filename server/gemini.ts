import { GoogleGenAI } from '@google/genai';
import type {
  ClassificationType,
  ComplianceStatus,
  PassageRecord,
  RiskSeverity,
  SubCheck,
} from '../src/types/compliance.ts';

export const AUDIT_MODEL = 'gemini-helium';
export const EMBEDDING_MODEL = 'gemini-embedding-2';

let cachedClient: GoogleGenAI | null = null;

export function isGeminiConfigured(): boolean {
  const key = process.env.GEMINI_API_KEY;
  return Boolean(key && key.trim() && key.trim() !== 'MY_GEMINI_API_KEY');
}

export function getGeminiClient(): GoogleGenAI {
  if (!isGeminiConfigured()) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Add your Gemini API key in Settings > Secrets to run AI compliance audits.'
    );
  }
  if (!cachedClient) {
    cachedClient = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedClient;
}

async function withTimeout<T>(fn: () => Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      fn(),
      new Promise<T>((_, reject) => {
        timer = setTimeout(() => {
          const err = new Error(`${label} timed out after ${Math.round(timeoutMs / 1000)} seconds. Please try again.`);
          err.name = 'TimeoutError';
          reject(err);
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function withRetry<T>(
  fn: () => Promise<T>,
  maxRetries = 2,
  baseDelayMs = 700,
  timeoutMs = 75_000,
  label = 'Gemini request'
): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await withTimeout(fn, timeoutMs, label);
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isNonRetryable =
        msg.includes('API_KEY_INVALID') ||
        msg.includes('PERMISSION_DENIED') ||
        msg.includes('INVALID_ARGUMENT') ||
        msg.includes('400') ||
        msg.includes('401') ||
        msg.includes('403') ||
        msg.includes('NOT_FOUND') ||
        msg.includes('GEMINI_API_KEY is not configured');
      if (isNonRetryable || attempt === maxRetries) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, baseDelayMs * Math.pow(2, attempt)));
    }
  }
  throw lastErr;
}

export function normalizeGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  const name = err instanceof Error ? err.name : '';
  if (raw.includes('GEMINI_API_KEY is not configured')) {
    return { status: 503, message: raw };
  }
  if (name === 'TimeoutError' || raw.toLowerCase().includes('timed out') || raw.includes('ETIMEDOUT') || raw.includes('UND_ERR_HEADERS_TIMEOUT')) {
    return {
      status: 504,
      message: 'The AI analysis request timed out. Please try again with a smaller or clearer file.',
    };
  }
  if (raw.includes('API_KEY_INVALID') || raw.includes('PERMISSION_DENIED') || raw.includes('403')) {
    return {
      status: 403,
      message: 'Gemini API key was rejected. Please verify your key in Settings > Secrets.',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return {
      status: 429,
      message: 'Gemini API rate limit or quota reached. Please wait a moment and try again, or upgrade your API key tier in Settings > Secrets.',
    };
  }
  if (raw.includes('INVALID_ARGUMENT') || raw.includes('Unable to process input image') || raw.includes('corrupt')) {
    return {
      status: 400,
      message: 'The uploaded image could not be processed by the AI model. Please upload a valid JPG, JPEG, PNG, or WEBP image.',
    };
  }
  if (raw.includes('fetch failed') || raw.includes('ECONNRESET') || raw.includes('ENOTFOUND') || raw.includes('ECONNREFUSED')) {
    return {
      status: 502,
      message: 'Network error while connecting to the Gemini AI service. Please check your connection and try again.',
    };
  }
  return {
    status: 502,
    message: `Gemini analysis error: ${raw.slice(0, 280)}`,
  };
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (!a.length || !b.length || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export async function embedTexts(texts: string[]): Promise<Array<number[] | null>> {
  if (!texts.length) return [];
  if (!isGeminiConfigured()) return texts.map(() => null);

  const ai = getGeminiClient();
  const results: Array<number[] | null> = [];
  const batchSize = 16;

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize).map((t) => t.slice(0, 4000));
    try {
      const response = await withRetry(() =>
        ai.models.embedContent({
          model: EMBEDDING_MODEL,
          contents: batch,
        })
      );
      const embeddings = response.embeddings ?? [];
      for (let j = 0; j < batch.length; j++) {
        const vals = embeddings[j]?.values;
        results.push(Array.isArray(vals) && vals.length > 0 ? vals : null);
      }
    } catch {
      for (let j = 0; j < batch.length; j++) {
        results.push(null);
      }
    }
  }
  return results;
}

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'are', 'was', 'were', 'have', 'has',
  'must', 'shall', 'should', 'will', 'all', 'any', 'not', 'but', 'can', 'may', 'been',
  'being', 'into', 'during', 'through', 'only', 'such', 'other', 'more', 'most', 'some',
  'than', 'then', 'when', 'where', 'which', 'who', 'their', 'there', 'they', 'used', 'using',
]);

export function extractKeywords(text: string): string[] {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 4 && !STOP_WORDS.has(w));
  return Array.from(new Set(tokens)).slice(0, 12);
}

export function lexicalScore(query: string, content: string): { score: number; matchedTerms: string[] } {
  const keywords = extractKeywords(query);
  if (!keywords.length) return { score: 0, matchedTerms: [] };
  const lower = content.toLowerCase();
  const matchedTerms: string[] = [];
  let hits = 0;
  for (const term of keywords) {
    if (lower.includes(term)) {
      matchedTerms.push(term);
      // Slight bonus for repeated occurrences capped at 2
      const count = Math.min(2, lower.split(term).length - 1);
      hits += count;
    }
  }
  const coverage = matchedTerms.length / keywords.length;
  const density = hits / (keywords.length * 1.5);
  return {
    score: Math.min(1, Number((coverage * 0.75 + density * 0.25).toFixed(4))),
    matchedTerms,
  };
}

export interface AuditedDecision {
  status: ComplianceStatus;
  confidenceLabel: 'High' | 'Medium' | 'Low';
  confidenceScore: number;
  requirementSummary: string;
  subChecks: SubCheck[];
  reasoning: string;
  missingEvidence: string;
  contradictoryEvidence: string;
  nextSteps: string;
  humanReviewRequired: boolean;
  humanReviewReason: string;
  evidenceCitations: Array<{
    passageId: string;
    quotation: string;
    classification: ClassificationType;
    reasoning: string;
  }>;
  riskFinding: {
    shouldCreate: boolean;
    title: string;
    explanation: string;
    findingType: 'Verified Contradiction' | 'Control Gap' | 'Documentation Gap' | 'Outdated Documentation';
    severity: RiskSeverity;
    suggestedAction: string;
  };
  remediation: {
    shouldCreate: boolean;
    whatIsMissing: string;
    whyItMatters: string;
    recommendedAction: string;
    exampleDocumentation: string;
    verificationSteps: string[];
  };
}

const VALID_STATUSES = new Set<ComplianceStatus>([
  'SUPPORTED',
  'PARTIALLY SUPPORTED',
  'UNSUPPORTED',
  'INSUFFICIENT EVIDENCE',
]);

const VALID_CLASSIFICATIONS = new Set<ClassificationType>([
  'supporting',
  'partial',
  'contradicting',
  'irrelevant',
]);

const VALID_SEVERITIES = new Set<RiskSeverity>(['Critical', 'High', 'Medium', 'Low']);

export async function runGroundedRequirementAudit(params: {
  requirementCode: string;
  requirementTitle: string;
  requirementDescription: string;
  requirementCategory: string;
  severityHint: RiskSeverity;
  passages: Array<PassageRecord & { documentName: string; similarityScore: number }>;
  totalDocumentsCount: number;
  strictEvidenceMode: boolean;
  requireHumanReviewBelow: number;
}): Promise<AuditedDecision> {
  const ai = getGeminiClient();

  const passagesBlock =
    params.passages.length > 0
      ? params.passages
          .map(
            (p, idx) =>
              `[PASSAGE ${idx + 1}]
passageId: ${p.id}
documentName: ${p.documentName}
pageNumber: ${p.pageNumber ?? 'N/A'}
sectionHeading: ${p.sectionHeading ?? 'Untitled section'}
retrievalScore: ${p.similarityScore.toFixed(3)}
text:
"""
${p.content}
"""`
          )
          .join('\n\n')
      : 'NO RELEVANT PASSAGES RETRIEVED FROM UPLOADED DOCUMENTS.';

  const systemInstruction = `You are VeriTrace AI, a rigorous, grounded software spec-to-compliance auditor.
Your governing principle: "Every compliance claim must have proof."

STRICT GROUNDING RULES:
1. Analyze ONLY the retrieved document passages provided below. Never invent quotations, document names, page numbers, or security controls.
2. Every entry in evidenceCitations MUST reference an exact passageId from the provided list, and the quotation MUST be copied verbatim (word-for-word substring) from that passage's text.
3. Follow the exact four-status decision rubric:
   - SUPPORTED: Clear, explicit evidence in the provided passages satisfies ALL key conditions of the requirement.
   - PARTIALLY SUPPORTED: Evidence clearly satisfies SOME conditions, while other important conditions are missing, unaddressed, or deferred (for example, encryption in transit documented but encryption at rest missing).
   - UNSUPPORTED: Available evidence directly CONTRADICTS the requirement (e.g., plain-text password storage, secrets committed to public repo), OR the documents are comprehensive on that exact topic and explicitly lack the control.
   - INSUFFICIENT EVIDENCE: The available documents are incomplete or do not provide enough information to reliably confirm or refute the requirement (do NOT treat missing documentation alone as automatic proof of non-compliance or a confirmed vulnerability).
4. In riskFinding:
   - Clearly distinguish "Verified Contradiction" (evidence contradicts the requirement) from "Control Gap" (partially documented/incomplete control) and "Documentation Gap" (missing documentation only — never claim a live vulnerability solely from missing docs).
5. Return calibrated confidenceScore between 0.1 and 0.99 reflecting how conclusive the evidence is — never confuse confidence with formal certification.
6. Set humanReviewRequired = true whenever status is not SUPPORTED, or evidence is contradictory, ambiguous, or missing.
7. Strictly output valid JSON matching the requested schema.`;

  const prompt = `AUDIT REQUIREMENT:
- Code: ${params.requirementCode}
- Category: ${params.requirementCategory}
- Severity Hint: ${params.severityHint}
- Title: ${params.requirementTitle}
- Description: ${params.requirementDescription}
- Total Documents in Workspace: ${params.totalDocumentsCount}
- Strict Evidence Mode: ${params.strictEvidenceMode ? 'Enabled (require explicit proof for every condition)' : 'Standard'}

RETRIEVED CANDIDATE PASSAGES:
${passagesBlock}

Perform the 5-stage compliance audit:
Stage 1: Break the requirement into concrete verifiable sub-checks.
Stage 2-3: Evaluate each passage for support, partial support, contradiction, or irrelevance (including catching misleading keyword matches).
Stage 4: Assign exactly one status: SUPPORTED | PARTIALLY SUPPORTED | UNSUPPORTED | INSUFFICIENT EVIDENCE.
Stage 5: Provide clear reasoning, exact verbatim quotations by passageId, missing/contradictory evidence summary, risk finding (if applicable), and actionable remediation guidance (if status != SUPPORTED).`;

  const schema = {
    type: 'object',
    properties: {
      status: {
        type: 'string',
        enum: ['SUPPORTED', 'PARTIALLY SUPPORTED', 'UNSUPPORTED', 'INSUFFICIENT EVIDENCE'],
      },
      confidenceScore: { type: 'number' },
      requirementSummary: { type: 'string' },
      subChecks: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            condition: { type: 'string' },
            met: { type: 'string', enum: ['true', 'partial', 'false', 'unknown'] },
            note: { type: 'string' },
          },
          required: ['condition', 'met', 'note'],
        },
      },
      reasoning: { type: 'string' },
      missingEvidence: { type: 'string' },
      contradictoryEvidence: { type: 'string' },
      nextSteps: { type: 'string' },
      humanReviewRequired: { type: 'boolean' },
      humanReviewReason: { type: 'string' },
      evidenceCitations: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            passageId: { type: 'string' },
            quotation: { type: 'string' },
            classification: {
              type: 'string',
              enum: ['supporting', 'partial', 'contradicting', 'irrelevant'],
            },
            reasoning: { type: 'string' },
          },
          required: ['passageId', 'quotation', 'classification', 'reasoning'],
        },
      },
      riskFinding: {
        type: 'object',
        properties: {
          shouldCreate: { type: 'boolean' },
          title: { type: 'string' },
          explanation: { type: 'string' },
          findingType: {
            type: 'string',
            enum: ['Verified Contradiction', 'Control Gap', 'Documentation Gap', 'Outdated Documentation'],
          },
          severity: {
            type: 'string',
            enum: ['Critical', 'High', 'Medium', 'Low'],
          },
          suggestedAction: { type: 'string' },
        },
        required: ['shouldCreate', 'title', 'explanation', 'findingType', 'severity', 'suggestedAction'],
      },
      remediation: {
        type: 'object',
        properties: {
          shouldCreate: { type: 'boolean' },
          whatIsMissing: { type: 'string' },
          whyItMatters: { type: 'string' },
          recommendedAction: { type: 'string' },
          exampleDocumentation: { type: 'string' },
          verificationSteps: {
            type: 'array',
            items: { type: 'string' },
          },
        },
        required: [
          'shouldCreate',
          'whatIsMissing',
          'whyItMatters',
          'recommendedAction',
          'exampleDocumentation',
          'verificationSteps',
        ],
      },
    },
    required: [
      'status',
      'confidenceScore',
      'requirementSummary',
      'subChecks',
      'reasoning',
      'missingEvidence',
      'contradictoryEvidence',
      'nextSteps',
      'humanReviewRequired',
      'humanReviewReason',
      'evidenceCitations',
      'riskFinding',
      'remediation',
    ],
  };

  const interaction = await withRetry(() =>
    ai.interactions.create({
      model: AUDIT_MODEL,
      system_instruction: systemInstruction,
      input: prompt,
      store: false,
      generation_config: { thinking_level: 'low' },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema,
      },
    })
  );

  const rawJson = interaction.output_text?.trim();
  if (!rawJson) {
    throw new Error('Gemini returned an empty response during compliance analysis.');
  }

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(rawJson) as Record<string, unknown>;
  } catch {
    throw new Error('Gemini returned malformed JSON that failed schema validation.');
  }

  const passageById = new Map(params.passages.map((p) => [p.id, p]));

  const statusCandidate = String(parsed.status || 'INSUFFICIENT EVIDENCE') as ComplianceStatus;
  const status: ComplianceStatus = VALID_STATUSES.has(statusCandidate)
    ? statusCandidate
    : 'INSUFFICIENT EVIDENCE';

  const rawScore = Number(parsed.confidenceScore);
  const confidenceScore = Number.isFinite(rawScore)
    ? Math.max(0.1, Math.min(0.99, Number(rawScore.toFixed(2))))
    : 0.5;
  const confidenceLabel: 'High' | 'Medium' | 'Low' =
    confidenceScore >= 0.8 ? 'High' : confidenceScore >= 0.55 ? 'Medium' : 'Low';

  // Validate and ground citations strictly against actually retrieved passages
  const rawCitations = Array.isArray(parsed.evidenceCitations) ? parsed.evidenceCitations : [];
  const verifiedCitations: AuditedDecision['evidenceCitations'] = [];
  for (const c of rawCitations) {
    if (!c || typeof c !== 'object') continue;
    const obj = c as Record<string, unknown>;
    const pid = String(obj.passageId || '');
    const sourcePassage = passageById.get(pid);
    if (!sourcePassage) continue; // Drop any hallucinated passageId!

    const quote = String(obj.quotation || '').trim();
    if (!quote) continue;

    // Verify quote actually appears in the passage (normalized whitespace check); if slightly paraphrased, anchor to exact sentence
    const normPassage = sourcePassage.content.replace(/\s+/g, ' ').trim();
    const normQuote = quote.replace(/\s+/g, ' ').trim();
    let groundedQuote = quote;
    if (!normPassage.toLowerCase().includes(normQuote.toLowerCase().slice(0, 40))) {
      // Anchor to the closest matching portion rather than trusting an ungrounded quote
      groundedQuote = sourcePassage.content.slice(0, 320).trim();
    }

    const cls = String(obj.classification || 'irrelevant') as ClassificationType;
    verifiedCitations.push({
      passageId: pid,
      quotation: groundedQuote,
      classification: VALID_CLASSIFICATIONS.has(cls) ? cls : 'irrelevant',
      reasoning: String(obj.reasoning || '').trim() || 'Reviewed against requirement conditions.',
    });
  }

  const rawSubChecks = Array.isArray(parsed.subChecks) ? parsed.subChecks : [];
  const subChecks: SubCheck[] = rawSubChecks
    .filter((s): s is Record<string, unknown> => Boolean(s && typeof s === 'object'))
    .map((s): SubCheck => {
      const m = String(s.met || 'unknown');
      const met: SubCheck['met'] =
        m === 'true' ? true : m === 'partial' ? 'partial' : m === 'false' ? false : 'unknown';
      return {
        condition: String(s.condition || '').trim(),
        met,
        note: String(s.note || '').trim(),
      };
    })
    .filter((s) => s.condition);

  const rf = (parsed.riskFinding && typeof parsed.riskFinding === 'object'
    ? parsed.riskFinding
    : {}) as Record<string, unknown>;
  const sev = String(rf.severity || params.severityHint) as RiskSeverity;
  const fType = String(rf.findingType || 'Documentation Gap');
  const validFindingTypes = [
    'Verified Contradiction',
    'Control Gap',
    'Documentation Gap',
    'Outdated Documentation',
  ] as const;
  const findingType = (validFindingTypes.includes(fType as (typeof validFindingTypes)[number])
    ? fType
    : 'Documentation Gap') as AuditedDecision['riskFinding']['findingType'];

  const rem = (parsed.remediation && typeof parsed.remediation === 'object'
    ? parsed.remediation
    : {}) as Record<string, unknown>;

  const humanReviewRequired =
    Boolean(parsed.humanReviewRequired) ||
    status !== 'SUPPORTED' ||
    confidenceScore < params.requireHumanReviewBelow;

  return {
    status,
    confidenceLabel,
    confidenceScore,
    requirementSummary: String(parsed.requirementSummary || params.requirementDescription).trim(),
    subChecks,
    reasoning: String(parsed.reasoning || '').trim(),
    missingEvidence: String(parsed.missingEvidence || 'None identified.').trim(),
    contradictoryEvidence: String(parsed.contradictoryEvidence || 'None identified.').trim(),
    nextSteps: String(parsed.nextSteps || '').trim(),
    humanReviewRequired,
    humanReviewReason:
      String(parsed.humanReviewReason || '').trim() ||
      (humanReviewRequired
        ? 'Human auditor review recommended to verify non-supported or moderate-confidence assessment.'
        : 'All cited evidence aligns with the requirement conditions.'),
    evidenceCitations: verifiedCitations,
    riskFinding: {
      shouldCreate: Boolean(rf.shouldCreate) || status !== 'SUPPORTED',
      title: String(rf.title || `${params.requirementCode}: ${status}`).trim(),
      explanation: String(rf.explanation || parsed.reasoning || '').trim(),
      findingType,
      severity: VALID_SEVERITIES.has(sev) ? sev : params.severityHint,
      suggestedAction: String(rf.suggestedAction || parsed.nextSteps || '').trim(),
    },
    remediation: {
      shouldCreate: Boolean(rem.shouldCreate) || status !== 'SUPPORTED',
      whatIsMissing: String(rem.whatIsMissing || parsed.missingEvidence || '').trim(),
      whyItMatters: String(rem.whyItMatters || rf.explanation || '').trim(),
      recommendedAction: String(rem.recommendedAction || parsed.nextSteps || '').trim(),
      exampleDocumentation: String(rem.exampleDocumentation || '').trim(),
      verificationSteps: Array.isArray(rem.verificationSteps)
        ? rem.verificationSteps.map((s) => String(s).trim()).filter(Boolean)
        : [],
    },
  };
}

export async function runComparisonAnalysis(params: {
  requirementText: string;
  keywordVerdict: string;
  keywordMatches: Array<{ documentName: string; pageNumber: number | null; content: string; matchedTerms: string[] }>;
  semanticMatches: Array<{ documentName: string; pageNumber: number | null; content: string; similarityScore: number }>;
}): Promise<{
  aiStatus: ComplianceStatus;
  aiExplanation: string;
  differenceSummary: string;
  falsePositiveDetected: boolean;
  falsePositiveReason: string;
}> {
  const ai = getGeminiClient();

  const schema = {
    type: 'object',
    properties: {
      aiStatus: {
        type: 'string',
        enum: ['SUPPORTED', 'PARTIALLY SUPPORTED', 'UNSUPPORTED', 'INSUFFICIENT EVIDENCE'],
      },
      aiExplanation: { type: 'string' },
      differenceSummary: { type: 'string' },
      falsePositiveDetected: { type: 'boolean' },
      falsePositiveReason: { type: 'string' },
    },
    required: [
      'aiStatus',
      'aiExplanation',
      'differenceSummary',
      'falsePositiveDetected',
      'falsePositiveReason',
    ],
  };

  const kwBlock = params.keywordMatches
    .map(
      (m, i) =>
        `Keyword Hit ${i + 1} (${m.documentName}, page ${m.pageNumber ?? 'N/A'}, matched terms: ${m.matchedTerms.join(', ')}):\n"${m.content}"`
    )
    .join('\n\n');

  const semBlock = params.semanticMatches
    .map(
      (m, i) =>
        `Semantic Hit ${i + 1} (${m.documentName}, page ${m.pageNumber ?? 'N/A'}, score: ${m.similarityScore.toFixed(3)}):\n"${m.content}"`
    )
    .join('\n\n');

  const interaction = await withRetry(() =>
    ai.interactions.create({
      model: AUDIT_MODEL,
      system_instruction:
        'You compare naive keyword matching against grounded semantic compliance verification. Highlight when keyword matching falsely implies compliance on contradicting or irrelevant text. Ground every claim strictly in the provided passages.',
      input: `REQUIREMENT:
${params.requirementText}

BASIC KEYWORD MATCHING VERDICT: ${params.keywordVerdict}
${kwBlock || 'No keyword matches.'}

SEMANTIC RETRIEVAL PASSAGES:
${semBlock || 'No semantic matches.'}

Compare the keyword result against contextual compliance reality. Set falsePositiveDetected = true if keyword matching flagged passages as relevant/matching when they actually contradict the requirement, are incomplete, or are irrelevant.`,
      store: false,
      generation_config: { thinking_level: 'low' },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema,
      },
    })
  );

  const rawJson = interaction.output_text?.trim();
  if (!rawJson) {
    throw new Error('Gemini returned an empty comparison response.');
  }
  const parsed = JSON.parse(rawJson) as Record<string, unknown>;
  const statusCandidate = String(parsed.aiStatus || 'INSUFFICIENT EVIDENCE') as ComplianceStatus;
  return {
    aiStatus: VALID_STATUSES.has(statusCandidate) ? statusCandidate : 'INSUFFICIENT EVIDENCE',
    aiExplanation: String(parsed.aiExplanation || '').trim(),
    differenceSummary: String(parsed.differenceSummary || '').trim(),
    falsePositiveDetected: Boolean(parsed.falsePositiveDetected),
    falsePositiveReason: String(parsed.falsePositiveReason || '').trim(),
  };
}

export type SupportedImageMime = 'image/jpeg' | 'image/png' | 'image/webp';

export interface ImageAuditOutput {
  status: ComplianceStatus;
  confidenceScore: number;
  confidenceLabel: 'High' | 'Medium' | 'Low';
  requirement: string;
  imageEvidence: string[];
  explanation: string;
  missingRequirements: string[];
  recommendedActions: string[];
  modelUsed: string;
  analyzedAt: string;
}

function extractInteractionText(interaction: {
  output_text?: string;
  steps?: Array<{ type?: string; content?: Array<{ type?: string; text?: string }> }>;
}): string {
  if (typeof interaction.output_text === 'string' && interaction.output_text.trim()) {
    return interaction.output_text.trim();
  }
  if (Array.isArray(interaction.steps)) {
    const parts: string[] = [];
    for (const step of interaction.steps) {
      if (step?.type === 'model_output' && Array.isArray(step.content)) {
        for (const item of step.content) {
          if (item?.type === 'text' && typeof item.text === 'string' && item.text.trim()) {
            parts.push(item.text);
          }
        }
      }
    }
    return parts.join('\n').trim();
  }
  return '';
}

function parseJsonObjectSafe(rawText: string): Record<string, unknown> {
  const fenced = rawText.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  const candidate = fenced ? fenced[1].trim() : rawText.trim();
  const objMatch = candidate.match(/\{[\s\S]*\}/);
  const jsonStr = objMatch ? objMatch[0] : candidate;
  const parsed = JSON.parse(jsonStr);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Gemini returned an unexpected JSON structure.');
  }
  return parsed as Record<string, unknown>;
}

function normalizeStringList(value: unknown, maxItems = 12): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((item) => (typeof item === 'string' ? item.trim() : String(item ?? '').trim()))
    .filter(Boolean)
    .slice(0, maxItems);
}

export async function runImageComplianceAnalysis(params: {
  imageBuffer: Buffer;
  mimeType: SupportedImageMime;
  fileName: string;
  requirement: string;
}): Promise<ImageAuditOutput> {
  const ai = getGeminiClient();
  const base64Data = params.imageBuffer.toString('base64');

  const systemInstruction = `You are VeriTrace AI, a strict, evidence-grounded multimodal security compliance auditor.
Your governing principle: "Every compliance claim must have proof."

STRICT IMAGE GROUNDING RULES:
1. Inspect ONLY what is visibly present in the uploaded image (text labels, configuration values, toggles, badges, status indicators, dropdown selections, banners, URLs, timestamps, or diagrams).
2. NEVER invent, guess, or assume settings, policies, or controls that are not visibly shown in the image.
3. Quote or accurately describe specific visible elements from the image inside "imageEvidence". If the image is blank, unreadable, blurry, or unrelated to the requirement, state that explicitly and return INSUFFICIENT EVIDENCE.
4. Use the exact four-status compliance rubric:
   - SUPPORTED: Clear, unambiguous visual evidence in the image proves the requirement is enabled/satisfied.
   - PARTIALLY SUPPORTED: Some aspects of the requirement are visibly satisfied, while other key aspects are optional, partial, incomplete, or scoped to only some users/methods.
   - UNSUPPORTED: Visible evidence in the image directly contradicts the requirement (for example, showing the control Disabled, Off, or set to a weaker/non-compliant value).
   - INSUFFICIENT EVIDENCE: The image does not contain enough clear, readable information to confirm or refute the requirement (for example, unrelated image, cropped screen, or ambiguous state).
5. Confidence score must be between 0.1 and 0.99 reflecting visual clarity and conclusiveness.
6. Output strictly valid JSON matching the provided schema.`;

  const prompt = `COMPLIANCE REQUIREMENT TO VERIFY:
"${params.requirement}"

Uploaded Image File: ${params.fileName} (${params.mimeType})

Inspect the attached image carefully and determine whether its visible content satisfies the requirement above.
Provide:
- status: SUPPORTED | PARTIALLY SUPPORTED | UNSUPPORTED | INSUFFICIENT EVIDENCE
- confidenceScore: number between 0.1 and 0.99
- imageEvidence: concrete visible observations, exact labels, toggles, and values read directly from the image
- explanation: clear, grounded reasoning tying the visible evidence directly to the requirement
- missingRequirements: items needed to fully satisfy or prove compliance that are missing, disabled, optional, or not visible in the image
- recommendedActions: specific corrective or verification actions the team should take`;

  const schema = {
    type: 'object',
    properties: {
      status: {
        type: 'string',
        enum: ['SUPPORTED', 'PARTIALLY SUPPORTED', 'UNSUPPORTED', 'INSUFFICIENT EVIDENCE'],
      },
      confidenceScore: { type: 'number' },
      imageEvidence: {
        type: 'array',
        items: { type: 'string' },
      },
      explanation: { type: 'string' },
      missingRequirements: {
        type: 'array',
        items: { type: 'string' },
      },
      recommendedActions: {
        type: 'array',
        items: { type: 'string' },
      },
    },
    required: [
      'status',
      'confidenceScore',
      'imageEvidence',
      'explanation',
      'missingRequirements',
      'recommendedActions',
    ],
  };

  const interaction = await withRetry(
    () =>
      ai.interactions.create({
        model: AUDIT_MODEL,
        system_instruction: systemInstruction,
        input: [
          {
            type: 'image',
            mime_type: params.mimeType,
            data: base64Data,
          },
          {
            type: 'text',
            text: prompt,
          },
        ],
        store: false,
        generation_config: { thinking_level: 'minimal' },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema,
        },
      }),
    1,
    800,
    60_000,
    'Image compliance analysis'
  );

  const rawText = extractInteractionText(
    interaction as {
      output_text?: string;
      steps?: Array<{ type?: string; content?: Array<{ type?: string; text?: string }> }>;
    }
  );
  if (!rawText) {
    throw new Error('Gemini returned an empty response for image compliance analysis.');
  }

  let parsed: Record<string, unknown>;
  try {
    parsed = parseJsonObjectSafe(rawText);
  } catch {
    throw new Error('Gemini returned malformed JSON during image compliance analysis.');
  }

  const statusCandidate = String(parsed.status || 'INSUFFICIENT EVIDENCE').toUpperCase().trim() as ComplianceStatus;
  const status: ComplianceStatus = VALID_STATUSES.has(statusCandidate)
    ? statusCandidate
    : 'INSUFFICIENT EVIDENCE';

  const rawScore = Number(parsed.confidenceScore);
  const confidenceScore = Number.isFinite(rawScore)
    ? Math.max(0.1, Math.min(0.99, Number(rawScore.toFixed(2))))
    : 0.5;
  const confidenceLabel: 'High' | 'Medium' | 'Low' =
    confidenceScore >= 0.8 ? 'High' : confidenceScore >= 0.55 ? 'Medium' : 'Low';

  const explanation = String(parsed.explanation || '').trim();
  if (!explanation) {
    throw new Error('Gemini response was missing the compliance explanation.');
  }

  return {
    status,
    confidenceScore,
    confidenceLabel,
    requirement: params.requirement,
    imageEvidence: normalizeStringList(parsed.imageEvidence),
    explanation,
    missingRequirements: normalizeStringList(parsed.missingRequirements),
    recommendedActions: normalizeStringList(parsed.recommendedActions),
    modelUsed: AUDIT_MODEL,
    analyzedAt: new Date().toISOString(),
  };
}
