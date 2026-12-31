import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Filter,
  Flag,
  Plus,
  Shield,
  Trash2,
  X,
} from 'lucide-react';
import {
  addKeywordFilter,
  blockUser,
  deleteKeywordFilter,
  extractErrorMessage,
  listBlockedUsers,
  listKeywordFilters,
  listMySafetyReports,
  submitSafetyReport,
  unblockUser,
} from '../services/api';
import type {
  BlockedUserResponse,
  KeywordFilterResponse,
  MySafetyReportItem,
  ReportReason,
  ReportTargetType,
} from '../types';

export interface ReportContextPreset {
  targetType: ReportTargetType;
  targetId: string;
  reportedUserId?: string;
  targetLabel?: string;
}

interface SafetyControlsSheetProps {
  open: boolean;
  onClose: () => void;
  currentUserId: string;
  initialTab?: 'keywords' | 'blocks' | 'report';
  reportPreset?: ReportContextPreset | null;
  onSafetyChanged?: () => void;
}

const REPORT_REASONS: Array<{
  value: ReportReason;
  label: string;
  urgent?: boolean;
}> = [
  { value: 'csae_suspected', label: 'Child safety / CSAE concern (1h priority)', urgent: true },
  { value: 'underage_user', label: 'Suspected underage user (<18) (1h priority)', urgent: true },
  { value: 'unsafe_meetup', label: 'Unsafe meetup venue or behavior' },
  { value: 'harassment', label: 'Harassment or unwanted contact' },
  { value: 'hate_or_explicit', label: 'Hate speech or explicit content' },
  { value: 'spam_scam', label: 'Spam, solicitation, or scam' },
  { value: 'impersonation', label: 'Impersonation or fake profile' },
  { value: 'other', label: 'Other safety concern' },
];

export const SafetyControlsSheet: React.FC<SafetyControlsSheetProps> = ({
  open,
  onClose,
  currentUserId,
  initialTab = 'keywords',
  reportPreset = null,
  onSafetyChanged,
}) => {
  const [activeTab, setActiveTab] = useState<'keywords' | 'blocks' | 'report'>(initialTab);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Keyword mutes
  const [keywords, setKeywords] = useState<KeywordFilterResponse[]>([]);
  const [newKeyword, setNewKeyword] = useState('');
  const [keywordBusy, setKeywordBusy] = useState(false);

  // Blocks
  const [blocks, setBlocks] = useState<BlockedUserResponse[]>([]);
  const [blockHandle, setBlockHandle] = useState('');
  const [blockBusy, setBlockBusy] = useState(false);

  // Reports
  const [reports, setReports] = useState<MySafetyReportItem[]>([]);
  const [reason, setReason] = useState<ReportReason>('unsafe_meetup');
  const [notes, setNotes] = useState('');
  const [reportBusy, setReportBusy] = useState(false);

  useEffect(() => {
    if (!open) return;
    setActiveTab(reportPreset ? 'report' : initialTab);
    setError(null);
    setNotice(null);
    void loadAll();
  }, [open, initialTab, reportPreset]);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [kwList, blkList, repList] = await Promise.all([
        listKeywordFilters(),
        listBlockedUsers(),
        listMySafetyReports(),
      ]);
      setKeywords(kwList);
      setBlocks(blkList);
      setReports(repList);
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not load safety controls.'));
    } finally {
      setLoading(false);
    }
  };

  if (!open) return null;

  const handleAddKeyword = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    const trimmed = newKeyword.trim();
    if (trimmed.length < 2) {
      setError('Keyword must be at least 2 characters.');
      return;
    }
    setKeywordBusy(true);
    try {
      const created = await addKeywordFilter(trimmed);
      setKeywords((prev) => [created, ...prev]);
      setNewKeyword('');
      setNotice(`Muted "${created.keyword}". Matching hangouts will stay hidden.`);
      onSafetyChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not add keyword filter.'));
    } finally {
      setKeywordBusy(false);
    }
  };

  const handleDeleteKeyword = async (filterId: string) => {
    setError(null);
    setNotice(null);
    try {
      await deleteKeywordFilter(filterId);
      setKeywords((prev) => prev.filter((k) => k.id !== filterId));
      onSafetyChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not remove keyword filter.'));
    }
  };

  const handleBlockByHandle = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    const cleaned = blockHandle.trim();
    if (!cleaned) return;
    setBlockBusy(true);
    try {
      const blocked = await blockUser({ handle: cleaned });
      setBlocks((prev) => [
        blocked,
        ...prev.filter((b) => b.blocked_user_id !== blocked.blocked_user_id),
      ]);
      setBlockHandle('');
      setNotice(
        `${blocked.display_name} has been blocked. Shared overlap visibility and DMs are immediately hidden.`
      );
      onSafetyChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not block that user.'));
    } finally {
      setBlockBusy(false);
    }
  };

  const handleUnblock = async (blockedUserId: string) => {
    setError(null);
    setNotice(null);
    try {
      await unblockUser(blockedUserId);
      setBlocks((prev) => prev.filter((b) => b.blocked_user_id !== blockedUserId));
      setNotice('User unblocked.');
      onSafetyChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not unblock user.'));
    }
  };

  const handleSubmitReport = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setReportBusy(true);
    try {
      const created = await submitSafetyReport({
        target_type: reportPreset?.targetType || 'user',
        target_id: reportPreset?.targetId || currentUserId,
        reported_user_id: reportPreset?.reportedUserId,
        reason,
        reporter_notes: notes.trim() || undefined,
      });
      setReports((prev) => [
        {
          id: created.id,
          target_type: created.target_type,
          reason: created.reason,
          severity: created.severity,
          status: created.status,
          created_at: created.created_at,
        },
        ...prev,
      ]);
      setNotes('');
      setNotice(
        created.severity === 'critical_csae'
          ? 'Priority safety report submitted (1-hour SLA triage). Thank you for helping keep Dayfold safe.'
          : 'Safety report submitted with a frozen evidence snapshot. Our team will review it promptly.'
      );
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not submit safety report.'));
    } finally {
      setReportBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/60 backdrop-blur-xs p-0 md:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="safety-sheet-title"
    >
      <div className="w-full md:max-w-lg max-h-[88vh] flex flex-col rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet overflow-hidden">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-stoneLine dark:border-night-border">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center shrink-0">
              <Shield className="w-5 h-5" />
            </div>
            <div>
              <h2
                id="safety-sheet-title"
                className="text-base font-bold text-ink dark:text-night-ink"
              >
                Safety Controls
              </h2>
              <p className="text-xs text-muted dark:text-night-muted">
                Keyword mutes, blocked travelers, and CSAE / abuse reporting.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close safety controls"
            className="p-2 rounded-xl text-muted hover:text-ink dark:hover:text-night-ink"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Tab Bar */}
        <div className="grid grid-cols-3 gap-1.5 px-5 py-3 bg-paper/70 dark:bg-night/60 border-b border-stoneLine dark:border-night-border">
          {(
            [
              { id: 'keywords', label: 'Keyword Mutes', icon: Filter, count: keywords.length },
              { id: 'blocks', label: 'Blocked', icon: Ban, count: blocks.length },
              { id: 'report', label: 'Report', icon: Flag, count: null },
            ] as const
          ).map(({ id, label, icon: Icon, count }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setActiveTab(id);
                  setError(null);
                  setNotice(null);
                }}
                className={`flex items-center justify-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition min-h-[38px] ${
                  active
                    ? 'bg-tealfold text-white shadow-xs'
                    : 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink border border-stoneLine dark:border-night-border hover:border-tealfold/60'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{label}</span>
                {count !== null && count > 0 && (
                  <span
                    className={`px-1.5 py-0.5 rounded-full text-[10px] font-bold ${
                      active
                        ? 'bg-white/20 text-white'
                        : 'bg-paper dark:bg-night text-muted dark:text-night-muted'
                    }`}
                  >
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 pb-[calc(1.25rem+env(safe-area-inset-bottom))]">
          {error && (
            <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {notice && (
            <div className="rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 px-3.5 py-2.5 text-xs text-tealfold dark:text-tealfold-bright flex items-start gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{notice}</span>
            </div>
          )}

          {loading ? (
            <p className="text-xs text-muted dark:text-night-muted py-4 text-center">
              Loading safety preferences…
            </p>
          ) : activeTab === 'keywords' ? (
            <div className="space-y-4">
              <p className="text-xs text-muted dark:text-night-muted leading-relaxed">
                Public hangouts matching any muted word or phrase are automatically hidden from your feed. Up to 50 keywords.
              </p>

              <form onSubmit={handleAddKeyword} className="flex gap-2">
                <input
                  type="text"
                  value={newKeyword}
                  onChange={(e) => setNewKeyword(e.target.value)}
                  placeholder="Add muted word (2–40 chars)"
                  maxLength={40}
                  className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm min-h-[42px]"
                />
                <button
                  type="submit"
                  disabled={keywordBusy || newKeyword.trim().length < 2}
                  className="inline-flex items-center gap-1 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-semibold px-4 py-2.5 text-xs transition min-h-[42px]"
                >
                  <Plus className="w-4 h-4" />
                  Mute
                </button>
              </form>

              {keywords.length === 0 ? (
                <div className="rounded-xl border border-dashed border-stoneLine dark:border-night-border p-4 text-center text-xs text-muted dark:text-night-muted">
                  No muted keywords yet.
                </div>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {keywords.map((kw) => (
                    <span
                      key={kw.id}
                      className="inline-flex items-center gap-1.5 rounded-full border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-1.5 text-xs font-medium text-ink dark:text-night-ink"
                    >
                      <span>{kw.keyword}</span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteKeyword(kw.id)}
                        aria-label={`Remove muted keyword ${kw.keyword}`}
                        className="text-muted hover:text-terracotta transition"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          ) : activeTab === 'blocks' ? (
            <div className="space-y-4">
              <p className="text-xs text-muted dark:text-night-muted leading-relaxed">
                Blocking is bidirectional and immediate: blocked users disappear from overlap counts, public hangouts, and any shared DMs are locked.
              </p>

              <form onSubmit={handleBlockByHandle} className="flex gap-2">
                <input
                  type="text"
                  value={blockHandle}
                  onChange={(e) => setBlockHandle(e.target.value)}
                  placeholder="Block by @handle"
                  className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm min-h-[42px]"
                />
                <button
                  type="submit"
                  disabled={blockBusy || !blockHandle.trim()}
                  className="inline-flex items-center gap-1 rounded-xl bg-terracotta hover:bg-terracotta/90 disabled:opacity-50 text-white font-semibold px-4 py-2.5 text-xs transition min-h-[42px]"
                >
                  <Ban className="w-3.5 h-3.5" />
                  Block
                </button>
              </form>

              {blocks.length === 0 ? (
                <div className="rounded-xl border border-dashed border-stoneLine dark:border-night-border p-4 text-center text-xs text-muted dark:text-night-muted">
                  You haven&apos;t blocked anyone.
                </div>
              ) : (
                <ul className="divide-y divide-stoneLine/70 dark:divide-night-border/70 rounded-xl border border-stoneLine dark:border-night-border overflow-hidden">
                  {blocks.map((b) => (
                    <li
                      key={b.blocked_user_id}
                      className="flex items-center justify-between gap-3 px-4 py-3 bg-paper/50 dark:bg-night/50"
                    >
                      <div className="min-w-0">
                        <p className="text-sm font-semibold text-ink dark:text-night-ink truncate">
                          {b.display_name}
                        </p>
                        {b.handle && (
                          <p className="text-xs text-muted dark:text-night-muted truncate">
                            @{b.handle}
                          </p>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleUnblock(b.blocked_user_id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-stoneLine dark:border-night-border bg-surface dark:bg-night-surface hover:border-tealfold px-3 py-1.5 text-xs font-semibold text-ink dark:text-night-ink transition"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Unblock
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              {reportPreset?.targetLabel && (
                <div className="rounded-xl border border-amberfold/40 bg-amberfold/10 px-3.5 py-2.5 text-xs text-ink dark:text-night-ink">
                  Reporting{' '}
                  <span className="font-bold">{reportPreset.targetLabel}</span>
                </div>
              )}

              <form onSubmit={handleSubmitReport} className="space-y-3">
                <div>
                  <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                    Reason
                  </label>
                  <select
                    value={reason}
                    onChange={(e) => setReason(e.target.value as ReportReason)}
                    className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[42px]"
                  >
                    {REPORT_REASONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                    Details (optional)
                  </label>
                  <textarea
                    rows={3}
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    maxLength={2000}
                    placeholder="Share context so our safety team can investigate quickly."
                    className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm"
                  />
                </div>

                <button
                  type="submit"
                  disabled={reportBusy}
                  className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-terracotta hover:bg-terracotta/90 disabled:opacity-50 text-white font-bold py-2.5 px-4 text-sm transition min-h-[44px]"
                >
                  <Flag className="w-4 h-4" />
                  {reportBusy ? 'Submitting report…' : 'Submit Safety Report'}
                </button>
              </form>

              {reports.length > 0 && (
                <div className="space-y-2 pt-2 border-t border-stoneLine dark:border-night-border">
                  <p className="text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
                    Your Recent Reports
                  </p>
                  <ul className="space-y-1.5">
                    {reports.slice(0, 5).map((r) => (
                      <li
                        key={r.id}
                        className="flex items-center justify-between gap-2 rounded-xl bg-paper dark:bg-night px-3 py-2 text-xs"
                      >
                        <span className="font-medium text-ink dark:text-night-ink truncate">
                          {r.reason.replace(/_/g, ' ')}
                        </span>
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase bg-tealfold/10 text-tealfold dark:text-tealfold-bright shrink-0">
                          {r.status.replace(/_/g, ' ')}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="pt-1 flex items-center justify-between text-xs text-muted dark:text-night-muted">
                <span>Zero tolerance for CSAE &amp; harassment.</span>
                <Link
                  to="/safety"
                  onClick={onClose}
                  className="font-semibold text-tealfold dark:text-tealfold-bright hover:underline"
                >
                  Full Safety Policy →
                </Link>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
