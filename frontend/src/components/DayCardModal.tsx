import React, { useEffect, useState } from 'react';
import { Download, Share2, X } from 'lucide-react';
import type { TripDayResponse, TripDetailResponse } from '../types';
import {
  renderDayCardCanvas,
  shareOrDownloadDayCard,
  type DayCardTheme,
} from '../services/dayCardCanvas';
import { useTheme } from '../context/ThemeContext';

interface DayCardModalProps {
  isOpen: boolean;
  trip: TripDetailResponse;
  day: TripDayResponse | null;
  onClose: () => void;
}

export const DayCardModal: React.FC<DayCardModalProps> = ({
  isOpen,
  trip,
  day,
  onClose,
}) => {
  const { resolvedTheme } = useTheme();
  const [cardTheme, setCardTheme] = useState<DayCardTheme>(
    resolvedTheme === 'dark' ? 'night' : 'paper'
  );
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!isOpen || !day) return;
    const canvas = renderDayCardCanvas(trip, day, cardTheme);
    setPreviewUrl(canvas.toDataURL('image/png'));
    setStatusMsg(null);
  }, [isOpen, trip, day, cardTheme]);

  if (!isOpen || !day) return null;

  const handleAction = async (preferShare: boolean) => {
    setBusy(true);
    setStatusMsg(null);
    try {
      const outcome = await shareOrDownloadDayCard(trip, day, cardTheme, preferShare);
      setStatusMsg(outcome === 'shared' ? 'Shared!' : 'Saved PNG to your device.');
    } catch {
      setStatusMsg('Could not export card image.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/60 backdrop-blur-xs p-0 md:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="day-card-title"
    >
      <div className="w-full md:max-w-md rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] md:p-6 space-y-4 max-h-[92dvh] overflow-y-auto">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2
              id="day-card-title"
              className="text-base font-bold text-ink dark:text-night-ink"
            >
              Day {day.day_index + 1} Share Card
            </h2>
            <p className="text-xs text-muted dark:text-night-muted">
              1080×1350 poster rendered offline in your browser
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

        {/* Theme Switcher */}
        <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border">
          {(['paper', 'night'] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setCardTheme(t)}
              className={`py-2 rounded-lg text-xs font-semibold capitalize transition ${
                cardTheme === t
                  ? 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink shadow-sm'
                  : 'text-muted dark:text-night-muted'
              }`}
            >
              {t === 'paper' ? 'Paper Light' : 'Night Slate'}
            </button>
          ))}
        </div>

        {/* Live Poster Preview */}
        <div className="rounded-xl overflow-hidden border border-stoneLine dark:border-night-border bg-paper dark:bg-night aspect-[4/5] flex items-center justify-center">
          {previewUrl ? (
            <img
              src={previewUrl}
              alt={`Day ${day.day_index + 1} Dayfold poster preview`}
              className="w-full h-full object-contain"
            />
          ) : (
            <span className="text-xs text-muted">Rendering preview…</span>
          )}
        </div>

        {statusMsg && (
          <p className="text-xs text-center font-medium text-tealfold dark:text-tealfold-bright">
            {statusMsg}
          </p>
        )}

        <div className="flex gap-2.5">
          <button
            type="button"
            disabled={busy}
            onClick={() => handleAction(true)}
            className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-60 text-white font-semibold py-3 px-4 text-sm transition min-h-[44px]"
          >
            <Share2 className="w-4 h-4" />
            Share Card
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => handleAction(false)}
            className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink font-semibold py-3 px-4 text-sm transition hover:border-tealfold min-h-[44px]"
          >
            <Download className="w-4 h-4" />
            Download PNG
          </button>
        </div>
      </div>
    </div>
  );
};
