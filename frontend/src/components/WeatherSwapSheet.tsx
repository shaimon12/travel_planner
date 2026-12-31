import React from 'react';
import { ArrowRight, CloudRain, Lock, X } from 'lucide-react';
import type { WeatherSwapDiffItem } from '../types';

interface WeatherSwapSheetProps {
  isOpen: boolean;
  swaps: WeatherSwapDiffItem[];
  isApplying: boolean;
  hasLockedStops: boolean;
  onApply: () => void;
  onClose: () => void;
}

export const WeatherSwapSheet: React.FC<WeatherSwapSheetProps> = ({
  isOpen,
  swaps,
  isApplying,
  hasLockedStops,
  onApply,
  onClose,
}) => {
  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/50 backdrop-blur-xs p-0 md:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="weather-swap-title"
    >
      <div className="w-full md:max-w-lg rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] md:p-6 space-y-4 max-h-[85dvh] overflow-y-auto">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-10 h-10 rounded-xl bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright flex items-center justify-center shrink-0">
              <CloudRain className="w-5 h-5" />
            </div>
            <div>
              <h2
                id="weather-swap-title"
                className="text-base font-bold text-ink dark:text-night-ink"
              >
                Weather-smart day swap
              </h2>
              <p className="text-xs text-muted dark:text-night-muted">
                Move indoor-heavy stops onto wetter or hotter days automatically.
              </p>
            </div>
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

        {swaps.length === 0 ? (
          <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 text-sm text-muted dark:text-night-muted">
            Your current day order already matches the latest forecast cleanly. No swaps needed.
          </div>
        ) : (
          <div className="space-y-3">
            {swaps.map((diff, idx) => {
              const fromBefore = Math.round(
                (diff.before_indoor_ratios[diff.from_date] ?? 0) * 100
              );
              const fromAfter = Math.round(
                (diff.after_indoor_ratios[diff.from_date] ?? 0) * 100
              );
              const toBefore = Math.round(
                (diff.before_indoor_ratios[diff.to_date] ?? 0) * 100
              );
              const toAfter = Math.round(
                (diff.after_indoor_ratios[diff.to_date] ?? 0) * 100
              );

              return (
                <div
                  key={`${diff.from_day_index}-${diff.to_day_index}-${idx}`}
                  className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold">
                    <span className="text-ink dark:text-night-ink">
                      Swap Day {diff.from_day_index + 1} ↔ Day {diff.to_day_index + 1}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright">
                      {diff.reason.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <p className="text-sm text-ink dark:text-night-ink leading-relaxed">
                    {diff.note}
                  </p>
                  <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
                    <div className="rounded-lg bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-2.5">
                      <p className="text-muted dark:text-night-muted">{diff.from_date}</p>
                      <p className="font-semibold text-ink dark:text-night-ink flex items-center gap-1 mt-0.5">
                        {fromBefore}% indoor
                        <ArrowRight className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                        {fromAfter}%
                      </p>
                    </div>
                    <div className="rounded-lg bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-2.5">
                      <p className="text-muted dark:text-night-muted">{diff.to_date}</p>
                      <p className="font-semibold text-ink dark:text-night-ink flex items-center gap-1 mt-0.5">
                        {toBefore}% indoor
                        <ArrowRight className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                        {toAfter}%
                      </p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {hasLockedStops && (
          <div className="flex items-start gap-2 rounded-xl bg-tealfold/5 dark:bg-tealfold-bright/10 border border-tealfold/20 px-3.5 py-2.5 text-xs text-tealfold dark:text-tealfold-bright">
            <Lock className="w-4 h-4 shrink-0 mt-0.5" />
            <span>
              Days containing locked stops are protected and never moved by weather swaps.
            </span>
          </div>
        )}

        <div className="flex flex-col sm:flex-row gap-2.5 pt-1">
          {swaps.length > 0 && (
            <button
              type="button"
              disabled={isApplying}
              onClick={onApply}
              className="flex-1 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-60 text-white font-semibold py-3 px-4 text-sm transition min-h-[44px]"
            >
              {isApplying ? 'Applying swap…' : 'Apply swap'}
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink font-semibold py-3 px-4 text-sm transition hover:border-tealfold min-h-[44px]"
          >
            {swaps.length > 0 ? 'Keep current order' : 'Done'}
          </button>
        </div>
      </div>
    </div>
  );
};
