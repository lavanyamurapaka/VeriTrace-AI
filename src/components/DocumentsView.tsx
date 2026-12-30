import { useEffect, useRef, useState } from 'react';
import {
  FileText,
  UploadCloud,
  Trash2,
  Search,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  BookOpen,
  Image as ImageIcon,
  Loader2,
  ShieldCheck,
  X,
} from 'lucide-react';
import { api } from '../lib/api';
import type { DocumentRecord, ImageComplianceResult, PassageRecord } from '../types/compliance';
import { ComplianceStatusLabel, formatBytes, formatDateTime } from './StatusIndicator';

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);
const IMAGE_MAX_BYTES = 10 * 1024 * 1024;

function isSupportedImageFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  const dotIdx = lower.lastIndexOf('.');
  const ext = dotIdx >= 0 ? lower.slice(dotIdx) : '';
  return IMAGE_EXTENSIONS.has(ext);
}

interface DocumentsViewProps {
  documents: DocumentRecord[];
  highlightTarget?: { documentId: string; passageId?: string | null; quotation?: string } | null;
  onDocumentsChanged: () => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

function renderHighlightedText(text: string, query: string, quotation?: string) {
  const needle = (quotation && quotation.trim().length >= 12 ? quotation.trim() : query.trim());
  if (!needle) return text;

  const lowerText = text.toLowerCase();
  const candidates = [needle, needle.slice(0, 60).trim(), needle.slice(0, 32).trim()].filter(
    (c) => c.length >= 4
  );

  for (const cand of candidates) {
    const idx = lowerText.indexOf(cand.toLowerCase());
    if (idx >= 0) {
      return (
        <>
          {text.slice(0, idx)}
          <mark className="bg-amber-200/90 text-slate-900 rounded px-0.5 font-medium">
            {text.slice(idx, idx + cand.length)}
          </mark>
          {text.slice(idx + cand.length)}
        </>
      );
    }
  }
  return text;
}

export function DocumentsView({
  documents,
  highlightTarget,
  onDocumentsChanged,
  onNotify,
}: DocumentsViewProps) {
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [passages, setPassages] = useState<PassageRecord[]>([]);
  const [loadingPassages, setLoadingPassages] = useState(false);
  const [searchText, setSearchText] = useState('');
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const passageRefs = useRef<Record<string, HTMLDivElement | null>>({});

  // Image-based multimodal compliance analysis state
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [imageRequirement, setImageRequirement] = useState(
    'Verify whether the uploaded image demonstrates that multi-factor authentication is enabled.'
  );
  const [analyzingImage, setAnalyzingImage] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);
  const [imageResult, setImageResult] = useState<ImageComplianceResult | null>(null);
  const [imageDragActive, setImageDragActive] = useState(false);
  const imageInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!imageFile) {
      setImagePreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(imageFile);
    setImagePreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [imageFile]);

  const selectImageFile = (file: File | null | undefined) => {
    if (!file) return;
    setImageError(null);
    setImageResult(null);
    if (!isSupportedImageFile(file)) {
      setImageError('Unsupported image format. Please select a JPG, JPEG, PNG, or WEBP image.');
      return;
    }
    if (file.size === 0) {
      setImageError('The selected image file is empty. Please choose a valid image.');
      return;
    }
    if (file.size > IMAGE_MAX_BYTES) {
      setImageError('Image exceeds the 10 MB size limit. Please upload a smaller image.');
      return;
    }
    setImageFile(file);
  };

  const clearSelectedImage = () => {
    setImageFile(null);
    setImageResult(null);
    setImageError(null);
    if (imageInputRef.current) imageInputRef.current.value = '';
  };

  const handleAnalyzeImage = async () => {
    if (!imageFile) {
      setImageError('Please upload a JPG, JPEG, PNG, or WEBP image first.');
      return;
    }
    const trimmedReq = imageRequirement.trim();
    if (trimmedReq.length < 5) {
      setImageError('Please enter a compliance requirement (at least 5 characters).');
      return;
    }
    setAnalyzingImage(true);
    setImageError(null);
    setImageResult(null);
    try {
      const result = await api.analyzeImageCompliance(imageFile, trimmedReq);
      setImageResult(result);
      onNotify('success', `Image compliance analysis complete: ${result.status}`);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to analyze the uploaded image. Please try again.';
      setImageError(msg);
      onNotify('error', msg);
    } finally {
      setAnalyzingImage(false);
    }
  };

  useEffect(() => {
    if (highlightTarget?.documentId) {
      setSelectedDocId(highlightTarget.documentId);
      setSearchText('');
    } else if (!selectedDocId && documents.length > 0) {
      setSelectedDocId(documents[0].id);
    } else if (selectedDocId && !documents.some((d) => d.id === selectedDocId)) {
      setSelectedDocId(documents[0]?.id ?? null);
    }
  }, [documents, highlightTarget, selectedDocId]);

  useEffect(() => {
    if (!selectedDocId) {
      setPassages([]);
      return;
    }
    let cancelled = false;
    setLoadingPassages(true);
    api
      .getDocumentPassages(selectedDocId, searchText)
      .then((res) => {
        if (!cancelled) setPassages(res.passages);
      })
      .catch((err) => {
        if (!cancelled) onNotify('error', err instanceof Error ? err.message : 'Unable to load passages.');
      })
      .finally(() => {
        if (!cancelled) setLoadingPassages(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDocId, searchText, onNotify]);

  useEffect(() => {
    if (highlightTarget?.passageId && passageRefs.current[highlightTarget.passageId]) {
      passageRefs.current[highlightTarget.passageId]?.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
      });
    }
  }, [passages, highlightTarget]);

  const handleFiles = async (files: FileList | File[]) => {
    const arr = Array.from(files);
    if (!arr.length) return;
    const imageFiles = arr.filter(isSupportedImageFile);
    const docFiles = arr.filter((f) => !isSupportedImageFile(f));
    if (imageFiles.length > 0) {
      selectImageFile(imageFiles[0]);
      onNotify('success', `Loaded "${imageFiles[0].name}" into Image Compliance Analysis below.`);
      if (!docFiles.length) {
        if (fileInputRef.current) fileInputRef.current.value = '';
        return;
      }
    }
    setUploading(true);
    try {
      const res = await api.uploadDocuments(docFiles);
      const ocrCount = res.documents.filter((d) => d.extractionStatus === 'ocr_needed').length;
      if (ocrCount > 0) {
        onNotify(
          'error',
          `Uploaded ${res.documents.length} file(s). ${ocrCount} document(s) require OCR because no embedded text was found.`
        );
      } else {
        onNotify('success', `Uploaded and processed ${res.documents.length} document(s).`);
      }
      if (res.documents[0]) setSelectedDocId(res.documents[0].id);
      onDocumentsChanged();
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDelete = async (doc: DocumentRecord) => {
    try {
      await api.deleteDocument(doc.id);
      onNotify('success', `Deleted ${doc.originalName}.`);
      onDocumentsChanged();
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const selectedDoc = documents.find((d) => d.id === selectedDocId) ?? null;

  return (
    <div className="space-y-6">
      {/* Glass Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          if (e.dataTransfer.files?.length) handleFiles(e.dataTransfer.files);
        }}
        className={`vt-glass rounded-2xl border-2 border-dashed p-6 sm:p-7 transition-all duration-200 ${
          dragActive
            ? 'border-indigo-500 bg-indigo-50/70 scale-[1.005]'
            : 'border-indigo-300/60 bg-gradient-to-r from-white/85 via-blue-50/50 to-violet-50/55'
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="flex items-start gap-4">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-cyan-400 via-blue-500 to-violet-600 text-white flex items-center justify-center shrink-0 shadow-lg shadow-indigo-500/25">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">Upload Technical Specifications</h2>
              <p className="text-sm text-slate-600 mt-0.5 leading-relaxed">
                Drag and drop PDF, DOCX, TXT, MD, JSON, or YAML files (up to 15 MB each). Scanned PDFs without text layers are transparently flagged as OCR Needed.
              </p>
            </div>
          </div>

          <div className="shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md,.json,.yaml,.yml"
              className="hidden"
              onChange={(e) => e.target.files && handleFiles(e.target.files)}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="px-5 py-2.5 vt-btn-primary disabled:opacity-60 text-sm font-semibold rounded-xl whitespace-nowrap shrink-0 cursor-pointer"
            >
              {uploading ? 'Extracting Text...' : 'Select Files'}
            </button>
          </div>
        </div>
      </div>

      {/* Image-Based Multimodal Compliance Analysis */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setImageDragActive(true);
        }}
        onDragLeave={() => setImageDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setImageDragActive(false);
          if (e.dataTransfer.files?.length) selectImageFile(e.dataTransfer.files[0]);
        }}
        className={`vt-glass rounded-2xl p-6 space-y-4 transition-all duration-200 ${
          imageDragActive ? 'ring-2 ring-indigo-500 bg-indigo-50/70' : ''
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-start gap-3.5">
            <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-violet-500 via-indigo-500 to-cyan-500 text-white flex items-center justify-center shrink-0 shadow-lg shadow-indigo-500/20">
              <ImageIcon className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">Image Compliance Analysis</h2>
              <p className="text-sm text-slate-600 mt-0.5 leading-relaxed">
                Upload a security configuration screenshot (JPG, JPEG, PNG, or WEBP up to 10 MB) and enter a compliance requirement for multimodal AI verification.
              </p>
            </div>
          </div>

          <div className="shrink-0 flex items-center gap-2">
            <input
              ref={imageInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.[0]) selectImageFile(e.target.files[0]);
              }}
            />
            <button
              type="button"
              onClick={() => imageInputRef.current?.click()}
              disabled={analyzingImage}
              className="px-4 py-2 vt-btn-secondary disabled:opacity-60 text-xs font-semibold rounded-xl whitespace-nowrap cursor-pointer"
            >
              {imageFile ? 'Change Image' : 'Select Image'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          <div className="lg:col-span-4">
            {imagePreviewUrl && imageFile ? (
              <div className="relative rounded-xl border border-indigo-200/70 bg-white/80 overflow-hidden">
                <img
                  src={imagePreviewUrl}
                  alt={imageFile.name}
                  className="w-full h-44 object-contain bg-slate-50"
                />
                <button
                  type="button"
                  onClick={clearSelectedImage}
                  disabled={analyzingImage}
                  title="Remove image"
                  className="absolute top-2 right-2 p-1 rounded-lg bg-slate-900/75 text-white hover:bg-slate-900 cursor-pointer disabled:opacity-50"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
                <div className="px-3 py-2 border-t border-indigo-100/80 text-xs text-slate-600 truncate">
                  <span className="font-medium text-slate-800">{imageFile.name}</span> · {formatBytes(imageFile.size)}
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => imageInputRef.current?.click()}
                className="w-full h-44 rounded-xl border-2 border-dashed border-indigo-200 hover:border-indigo-400 bg-white/60 flex flex-col items-center justify-center gap-2 text-slate-500 hover:text-indigo-700 transition-colors cursor-pointer"
              >
                <ImageIcon className="w-7 h-7 opacity-75" />
                <span className="text-xs font-medium">Drop or click to upload JPG, JPEG, PNG, or WEBP</span>
              </button>
            )}
          </div>

          <div className="lg:col-span-8 space-y-3">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Compliance Requirement to Verify
              </label>
              <textarea
                rows={3}
                value={imageRequirement}
                onChange={(e) => setImageRequirement(e.target.value)}
                placeholder="Example: Verify whether the uploaded image demonstrates that multi-factor authentication is enabled."
                className="w-full px-3.5 py-2.5 text-sm rounded-xl vt-input resize-none"
              />
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleAnalyzeImage}
                disabled={analyzingImage || !imageFile || !imageRequirement.trim()}
                className="inline-flex items-center gap-2 px-5 py-2.5 vt-btn-primary disabled:opacity-50 text-sm font-semibold rounded-xl whitespace-nowrap cursor-pointer"
              >
                {analyzingImage ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <ShieldCheck className="w-4 h-4" />
                )}
                {analyzingImage ? 'Analyzing Image...' : 'Analyze Image'}
              </button>
              {analyzingImage && (
                <span className="text-xs text-slate-500">
                  Inspecting visible image evidence against your requirement...
                </span>
              )}
            </div>

            {imageError && (
              <div className="rounded-xl bg-rose-50/90 border border-rose-200 px-4 py-3 text-xs text-rose-800 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                <span>{imageError}</span>
              </div>
            )}
          </div>
        </div>

        {imageResult && (
          <div className="rounded-xl bg-white/85 border border-indigo-200/70 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-indigo-100/80 pb-3">
              <div>
                <div className="text-xs text-slate-500">
                  Analyzed <span className="font-semibold text-slate-700">{imageResult.fileName}</span> · Confidence{' '}
                  <span className="font-mono font-semibold text-indigo-700 tabular-nums">
                    {Math.round(imageResult.confidenceScore * 100)}% ({imageResult.confidenceLabel})
                  </span>
                </div>
                <p className="text-xs font-medium text-slate-700 mt-1">{imageResult.requirement}</p>
              </div>
              <ComplianceStatusLabel status={imageResult.status} />
            </div>

            <div className="space-y-1.5">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wide">Explanation</h4>
              <p className="text-sm text-slate-700 leading-relaxed">{imageResult.explanation}</p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="rounded-xl bg-blue-50/60 border border-blue-100 p-3.5 space-y-1.5">
                <h4 className="text-xs font-bold text-blue-900">Image Evidence</h4>
                {imageResult.imageEvidence.length > 0 ? (
                  <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
                    {imageResult.imageEvidence.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs text-slate-500">No relevant visual evidence identified.</p>
                )}
              </div>

              <div className="rounded-xl bg-amber-50/60 border border-amber-100 p-3.5 space-y-1.5">
                <h4 className="text-xs font-bold text-amber-900">Missing Requirements</h4>
                {imageResult.missingRequirements.length > 0 ? (
                  <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
                    {imageResult.missingRequirements.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs text-slate-500">None identified.</p>
                )}
              </div>

              <div className="rounded-xl bg-emerald-50/60 border border-emerald-100 p-3.5 space-y-1.5">
                <h4 className="text-xs font-bold text-emerald-900">Recommended Corrective Actions</h4>
                {imageResult.recommendedActions.length > 0 ? (
                  <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
                    {imageResult.recommendedActions.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-xs text-slate-500">No corrective actions required.</p>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Document Library + Passage Preview */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 vt-glass rounded-2xl overflow-hidden">
          <div className="px-5 py-4 border-b border-indigo-100/80 flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900">
              Uploaded Documents ({documents.length})
            </h3>
          </div>

          {documents.length === 0 ? (
            <div className="p-8 text-center">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-500/15 to-indigo-500/15 text-indigo-600 flex items-center justify-center mx-auto mb-2.5">
                <FileText className="w-5 h-5" />
              </div>
              <p className="text-sm font-semibold text-slate-800">No documents uploaded</p>
              <p className="text-xs text-slate-500 mt-1">
                Upload your architecture docs or run Demo Audit from the Dashboard to load sample specs.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-indigo-100/60 max-h-[600px] overflow-y-auto">
              {documents.map((doc) => {
                const active = doc.id === selectedDocId;
                return (
                  <div
                    key={doc.id}
                    onClick={() => setSelectedDocId(doc.id)}
                    className={`p-4 cursor-pointer transition-colors ${
                      active
                        ? 'bg-gradient-to-r from-blue-50/90 via-indigo-50/75 to-violet-50/70'
                        : 'hover:bg-indigo-50/35'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <FileText
                            className={`w-4 h-4 shrink-0 ${
                              active ? 'text-indigo-600' : 'text-cyan-600'
                            }`}
                          />
                          <span className="text-sm font-semibold text-slate-900 truncate">
                            {doc.originalName}
                          </span>
                        </div>
                        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-slate-500 tabular-nums">
                          <span>{formatBytes(doc.fileSize)}</span>
                          <span aria-hidden="true">·</span>
                          <span>{doc.pageCount !== null ? `${doc.pageCount} pages` : 'No fixed pages'}</span>
                          <span aria-hidden="true">·</span>
                          <span>{doc.passageCount} passages</span>
                          {doc.isDemo && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span className="text-violet-700 font-semibold">Demo</span>
                            </>
                          )}
                        </div>
                        <div className="mt-1.5 flex items-center gap-1.5 text-xs font-medium">
                          {doc.extractionStatus === 'processed' ? (
                            <span className="inline-flex items-center gap-1 text-emerald-700">
                              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" /> Extracted · {doc.embeddedCount} embedded
                            </span>
                          ) : doc.extractionStatus === 'ocr_needed' ? (
                            <span className="inline-flex items-center gap-1 text-amber-700">
                              <AlertTriangle className="w-3.5 h-3.5 text-amber-500" /> OCR Needed
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-rose-700">
                              <XCircle className="w-3.5 h-3.5 text-rose-500" /> Extraction Failed
                            </span>
                          )}
                        </div>
                      </div>

                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDelete(doc);
                        }}
                        title="Delete document"
                        className="p-1.5 text-slate-400 hover:text-rose-600 rounded-lg hover:bg-rose-50 transition-colors shrink-0 cursor-pointer"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 vt-glass rounded-2xl overflow-hidden">
          <div className="px-5 py-4 border-b border-indigo-100/80 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="min-w-0">
              <h3 className="text-sm font-bold text-slate-900 truncate">
                {selectedDoc ? selectedDoc.originalName : 'Extracted Content Preview'}
              </h3>
              {selectedDoc && (
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  Uploaded {formatDateTime(selectedDoc.uploadedAt)}
                  {selectedDoc.versionDate ? ` · Doc date ${selectedDoc.versionDate}` : ''}
                </p>
              )}
            </div>

            {selectedDoc && (
              <div className="relative w-full sm:w-64 shrink-0">
                <Search className="w-3.5 h-3.5 text-indigo-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  placeholder="Search extracted text..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs rounded-xl vt-input"
                />
              </div>
            )}
          </div>

          {!selectedDoc ? (
            <div className="p-12 text-center">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-indigo-500/15 to-violet-500/15 text-indigo-600 flex items-center justify-center mx-auto mb-2.5">
                <BookOpen className="w-5 h-5" />
              </div>
              <p className="text-sm text-slate-500">Select a document to inspect extracted passages and metadata.</p>
            </div>
          ) : selectedDoc.extractionStatus !== 'processed' ? (
            <div className="p-8">
              <div className="bg-amber-50/90 border border-amber-200 rounded-xl p-5 text-sm text-amber-900">
                <div className="font-semibold flex items-center gap-2 mb-1">
                  <AlertTriangle className="w-4 h-4 text-amber-600" />
                  {selectedDoc.extractionStatus === 'ocr_needed' ? 'OCR Required for This Document' : 'Extraction Error'}
                </div>
                <p className="leading-relaxed">{selectedDoc.extractionNote}</p>
              </div>
            </div>
          ) : loadingPassages ? (
            <div className="p-6 space-y-3 animate-pulse">
              {[1, 2, 3].map((k) => (
                <div key={k} className="h-24 bg-indigo-50/70 rounded-xl" />
              ))}
            </div>
          ) : passages.length === 0 ? (
            <div className="p-10 text-center text-sm text-slate-500">
              No passages matched "{searchText}".
            </div>
          ) : (
            <div className="divide-y divide-indigo-100/60 max-h-[600px] overflow-y-auto p-5 space-y-4">
              {selectedDoc.extractionNote && (
                <p className="text-xs text-slate-500 pb-2">{selectedDoc.extractionNote}</p>
              )}
              {passages.map((p, idx) => {
                const isTargeted =
                  highlightTarget?.documentId === selectedDoc.id &&
                  highlightTarget?.passageId === p.id;
                return (
                  <div
                    key={p.id}
                    ref={(el) => {
                      passageRefs.current[p.id] = el;
                    }}
                    className={`pt-4 first:pt-0 rounded-xl transition-colors ${
                      isTargeted ? 'bg-amber-50/80 p-3.5 ring-1 ring-amber-300' : ''
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500 mb-1.5">
                      <span className="font-mono font-semibold text-indigo-700">
                        Passage {idx + 1}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{p.pageNumber !== null ? `Page ${p.pageNumber}` : 'Unpaged text'}</span>
                      {p.sectionHeading && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-medium text-cyan-700">{p.sectionHeading}</span>
                        </>
                      )}
                      {p.hasEmbedding && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="text-emerald-700 font-medium">Vector indexed</span>
                        </>
                      )}
                    </div>
                    <p className="text-sm text-slate-800 leading-relaxed whitespace-pre-wrap">
                      {renderHighlightedText(
                        p.content,
                        searchText,
                        isTargeted ? highlightTarget?.quotation : undefined
                      )}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
