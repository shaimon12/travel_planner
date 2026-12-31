import React, { useState } from 'react';
import { Calendar, Check, Copy, Globe, Image, Lock, X } from 'lucide-react';
import type { TripDetailResponse } from '../types';
import { downloadTripIcs } from '../services/api';

interface ShareSheetProps {
  isOpen: boolean;
  trip: TripDetailResponse;
  isUpdatingShare: boolean;
  onTogglePublicShare: (enabled: boolean) => void;
  onOpenDayCard: () => void;
  onClose: () => void;
}

export const ShareSheet: React.FC<ShareSheetProps> = ({
  isOpen,
  trip,
  isUpdatingShare,
  onTogglePublicShare,
  onOpenDayCard,
  onClose,
}) => {
  const [copied, setCopied] = useState(false);
  const [icsBusy, setIcsBusy] = useState(false);
  const [icsError, setIcsError] = useState<string | null>(null);

  if (!isOpen) return null;

  const shareOrigin =
    typeof window !== 'undefined' && window.location.origin
      ? window.location.origin
      : 'https://travel-planner-ai.com';
  const shareUrl = trip.share_slug ? `${shareOrigin}/s/${trip.share_slug}` : '';

  const handleCopy = async () => {
    if (!shareUrl) return;
    try {
      await navigator.clipboard.writeText(shareUrl);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
    }
  };

  const handleDownloadIcs = async () => {
    setIcsBusy(true);
    setIcsError(null);
    try {
      await downloadTripIcs(trip.id, trip.share_slug);
    } catch {
      setIcsError('Calendar export requires an internet connection.');
    } finally {
      setIcsBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/50 backdrop-blur-xs p-0 md:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="share-sheet-title"
    >
      <div className="w-full md:max-w-md rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] md:p-6 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2
              id="share-sheet-title"
              className="text-base font-bold text-ink dark:text-night-ink"
            >
              Share & Export
            </h2>
            <p className="text-xs text-muted dark:text-night-muted">
              Private notes and personal details are never included in shared links.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="p-2 rounded-xl text-muted hover:text-ink dark:hover:text-night-ink hover:bg-paper dark:hover:bg-night transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Public Share Toggle */}
        <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 space-y-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              {trip.is_public_share ? (
                <Globe className="w-5 h-5 text-tealfold dark:text-tealfold-bright shrink-0" />
              ) : (
                <Lock className="w-5 h-5 text-muted shrink-0" />
              )}
              <div className="min-w-0">
                <p className="text-sm font-semibold text-ink dark:text-night-ink">
                  Public share link
                </p>
                <p className="text-xs text-muted dark:text-night-muted">
                  {trip.is_public_share
                    ? 'Anyone with the link can view & remix'
                    : 'Private — only visible to you'}
                </p>
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={trip.is_public_share}
              disabled={isUpdatingShare}
              onClick={() => onTogglePublicShare(!trip.is_public_share)}
              className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full transition-colors ${
                trip.is_public_share
                  ? 'bg-tealfold dark:bg-tealfold-bright'
                  : 'bg-stoneLine dark:bg-night-border'
              }`}
            >
              <span
                className={`inline-block h-5 w-5 transform rounded-full bg-white shadow transition-transform ${
                  trip.is_public_share ? 'translate-x-6' : 'translate-x-1'
                }`}
              />
            </button>
          </div>

          {trip.is_public_share && shareUrl && (
            <div className="flex items-center gap-2 pt-1">
              <input
                type="text"
                readOnly
                value={shareUrl}
                aria-label="Public share link"
                className="flex-1 min-w-0 rounded-lg bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border px-3 py-2 text-xs text-ink dark:text-night-ink font-mono"
              />
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 rounded-lg bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-3 py-2 text-xs transition min-h-[38px]"
              >
                {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>
          )}
        </div>

        {/* Action Buttons */}
        <div className="space-y-2">
          <button
            type="button"
            onClick={() => {
              onClose();
              onOpenDayCard();
            }}
            className="w-full flex items-center justify-between gap-3 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-3 text-left transition min-h-[48px]"
          >
            <div className="flex items-center gap-3">
              <Image className="w-5 h-5 text-tealfold dark:text-tealfold-bright shrink-0" />
              <div>
                <p className="text-sm font-semibold text-ink dark:text-night-ink">
                  Day Card Studio
                </p>
                <p className="text-xs text-muted dark:text-night-muted">
                  Export a 1080×1350 visual day poster PNG
                </p>
              </div>
            </div>
          </button>

          <button
            type="button"
            disabled={icsBusy}
            onClick={handleDownloadIcs}
            className="w-full flex items-center justify-between gap-3 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold disabled:opacity-60 px-4 py-3 text-left transition min-h-[48px]"
          >
            <div className="flex items-center gap-3">
              <Calendar className="w-5 h-5 text-tealfold dark:text-tealfold-bright shrink-0" />
              <div>
                <p className="text-sm font-semibold text-ink dark:text-night-ink">
                  {icsBusy ? 'Preparing calendar…' : 'Export to Calendar (.ics)'}
                </p>
                <p className="text-xs text-muted dark:text-night-muted">
                  Apple Calendar, Google Calendar, Outlook
                </p>
              </div>
            </div>
          </button>

          {icsError && (
            <p className="text-xs text-terracotta dark:text-terracotta-bright px-1">
              {icsError}
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
