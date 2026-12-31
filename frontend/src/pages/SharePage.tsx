import React, { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  Calendar,
  CloudRain,
  Compass,
  ExternalLink,
  Footprints,
  GitFork,
  Loader2,
  Sun,
  TrainFront,
  X,
} from 'lucide-react';
import {
  extractErrorMessage,
  getSharedTrip,
  remixSharedTrip,
} from '../services/api';
import { DayRouteMap } from '../components/DayRouteMap';
import { useAuth } from '../context/AuthContext';
import type { Pace, PublicSharedTripResponse } from '../types';

function addDaysIso(base: Date, days: number): string {
  const d = new Date(base);
  d.setDate(d.getDate() + days);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(
    d.getDate()
  ).padStart(2, '0')}`;
}

function formatDayChip(iso: string): string {
  const p = iso.split('-').map(Number);
  if (p.length !== 3) return iso;
  return new Date(p[0], p[1] - 1, p[2]).toLocaleDateString('en-US', {
    weekday: 'short',
    day: 'numeric',
  });
}

function formatTimeShort(raw: string | null): string {
  return raw ? raw.slice(0, 5) : '';
}

export const SharePage: React.FC = () => {
  const { slug } = useParams<{ slug: string }>();
  const navigate = useNavigate();
  const { user, addGuestTripId } = useAuth();

  const [shared, setShared] = useState<PublicSharedTripResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedDayIndex, setSelectedDayIndex] = useState(0);

  // Remix sheet state
  const [remixOpen, setRemixOpen] = useState(false);
  const [remixStart, setRemixStart] = useState(() => addDaysIso(new Date(), 7));
  const [remixEnd, setRemixEnd] = useState(() => addDaysIso(new Date(), 10));
  const [remixPace, setRemixPace] = useState<Pace>('balanced');
  const [remixBusy, setRemixBusy] = useState(false);
  const [remixError, setRemixError] = useState<string | null>(null);

  useEffect(() => {
    if (!slug) return;
    let active = true;
    setLoading(true);
    setErrorMsg(null);
    getSharedTrip(slug)
      .then((data) => {
        if (!active) return;
        setShared(data);
        const origDays = Math.max(1, data.days.length);
        const nextStart = addDaysIso(new Date(), 7);
        setRemixStart(nextStart);
        setRemixEnd(addDaysIso(new Date(), 7 + origDays - 1));
        if (
          data.pace === 'relaxed' ||
          data.pace === 'balanced' ||
          data.pace === 'packed'
        ) {
          setRemixPace(data.pace);
        }
      })
      .catch((err) => {
        if (!active) return;
        setErrorMsg(
          extractErrorMessage(err, 'This shared itinerary could not be found.')
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [slug]);

  const activeDay = useMemo(() => {
    if (!shared || shared.days.length === 0) return null;
    return (
      shared.days.find((d) => d.day_index === selectedDayIndex) ?? shared.days[0]
    );
  }, [shared, selectedDayIndex]);

  const handleRemixSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!slug) return;
    setRemixBusy(true);
    setRemixError(null);
    try {
      const remixed = await remixSharedTrip(slug, {
        start_date: remixStart,
        end_date: remixEnd,
        pace: remixPace,
      });
      if (!user) {
        addGuestTripId(remixed.id);
      }
      navigate(`/trips/${remixed.id}`);
    } catch (err) {
      setRemixError(extractErrorMessage(err, 'Could not remix this trip.'));
    } finally {
      setRemixBusy(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-dvh bg-paper dark:bg-night flex items-center justify-center p-6">
        <Loader2 className="w-7 h-7 animate-spin text-tealfold dark:text-tealfold-bright" />
      </div>
    );
  }

  if (!shared) {
    return (
      <div className="min-h-dvh bg-paper dark:bg-night flex items-center justify-center p-6">
        <div className="max-w-md w-full rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-6 text-center space-y-4 shadow-card">
          <img
            src="/icons/favicon.svg"
            alt="Dayfold"
            className="w-10 h-10 rounded-xl mx-auto"
          />
          <h1 className="text-xl font-bold text-ink dark:text-night-ink">
            Shared trip unavailable
          </h1>
          <p className="text-sm text-muted dark:text-night-muted">
            {errorMsg || 'This itinerary may be private or no longer shared.'}
          </p>
          <Link
            to="/plan"
            className="inline-flex items-center gap-2 rounded-xl bg-tealfold text-white font-semibold px-5 py-3 text-sm"
          >
            <Compass className="w-4 h-4" />
            Plan your own trip
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-dvh bg-paper dark:bg-night text-ink dark:text-night-ink">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 bg-paper/95 dark:bg-night/95 backdrop-blur-md border-b border-stoneLine dark:border-night-border px-4 sm:px-6 py-3 pt-safe">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-3">
          <Link to="/plan" className="flex items-center gap-2.5">
            <img
              src="/icons/favicon.svg"
              alt="Dayfold"
              className="w-8 h-8 rounded-lg"
            />
            <span className="text-base font-bold tracking-tight">Dayfold</span>
          </Link>
          <button
            type="button"
            onClick={() => setRemixOpen(true)}
            className="inline-flex items-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-4 py-2.5 text-sm transition min-h-[42px]"
          >
            <GitFork className="w-4 h-4" />
            Remix for my dates
          </button>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6 pb-16">
        {/* Hero Summary */}
        <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1.5">
              <div className="inline-flex items-center gap-2 text-xs font-semibold text-tealfold dark:text-tealfold-bright">
                <span>
                  {shared.destination.name}, {shared.destination.country_code}
                </span>
                <span>·</span>
                <span className="capitalize">{shared.pace} pace</span>
                {shared.fork_count > 0 && (
                  <>
                    <span>·</span>
                    <span>{shared.fork_count} remixes</span>
                  </>
                )}
              </div>
              <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight">
                {shared.title}
              </h1>
              <p className="text-xs sm:text-sm text-muted dark:text-night-muted flex items-center gap-1.5">
                <Calendar className="w-4 h-4" />
                {shared.start_date} to {shared.end_date} ({shared.days.length} days)
              </p>
            </div>

            <div className="grid grid-cols-3 gap-2.5 text-center">
              <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border px-3.5 py-2.5">
                <p className="text-lg font-extrabold text-tealfold dark:text-tealfold-bright">
                  {shared.metrics.route_efficiency_score}
                </p>
                <p className="text-[11px] text-muted dark:text-night-muted">
                  Route score
                </p>
              </div>
              <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border px-3.5 py-2.5">
                <p className="text-lg font-extrabold">
                  {shared.metrics.total_stops}
                </p>
                <p className="text-[11px] text-muted dark:text-night-muted">
                  Stops
                </p>
              </div>
              <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border px-3.5 py-2.5">
                <p className="text-lg font-extrabold">
                  {shared.metrics.total_distance_km.toFixed(1)}
                </p>
                <p className="text-[11px] text-muted dark:text-night-muted">
                  km total
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Day Strip */}
        <div className="flex gap-2.5 overflow-x-auto no-scrollbar pb-1">
          {shared.days.map((day) => {
            const selected = day.day_index === (activeDay?.day_index ?? 0);
            const w = day.weather_summary_json;
            return (
              <button
                key={day.day_index}
                type="button"
                onClick={() => setSelectedDayIndex(day.day_index)}
                className={`shrink-0 rounded-2xl border px-3.5 py-2.5 text-left transition min-w-[138px] ${
                  selected
                    ? 'bg-tealfold text-white border-tealfold'
                    : 'bg-surface dark:bg-night-surface border-stoneLine dark:border-night-border text-ink dark:text-night-ink hover:border-tealfold/60'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-xs font-bold">
                  <span>
                    Day {day.day_index + 1} · {formatDayChip(day.trip_date)}
                  </span>
                  {w?.temp_max_c != null && (
                    <span className="inline-flex items-center gap-0.5 text-[11px]">
                      {w.is_rain_heavy ? (
                        <CloudRain className="w-3 h-3" />
                      ) : (
                        <Sun className="w-3 h-3" />
                      )}
                      {Math.round(w.temp_max_c)}°C
                    </span>
                  )}
                </div>
                <p
                  className={`text-[11px] truncate mt-1 ${
                    selected ? 'text-white/80' : 'text-muted dark:text-night-muted'
                  }`}
                >
                  {day.area_label || `${day.items.length} stops`}
                </p>
              </button>
            );
          })}
        </div>

        {/* Split-Pane Read-Only Stops + Map */}
        {activeDay && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7 space-y-3">
              {activeDay.items.map((item, idx) => {
                const mins =
                  idx > 0 && item.travel_from_prev_sec
                    ? Math.max(1, Math.round(item.travel_from_prev_sec / 60))
                    : null;
                return (
                  <div key={`${activeDay.day_index}-${item.position}`} className="space-y-2">
                    {mins && (
                      <div className="flex items-center gap-2 pl-5 text-xs text-muted dark:text-night-muted">
                        <span className="w-px h-4 bg-stoneLine dark:bg-night-border" />
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border font-medium">
                          {(item.travel_mode_from_prev || '').toLowerCase() === 'walking' ? (
                            <Footprints className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                          ) : (
                            <TrainFront className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                          )}
                          {mins} min{' '}
                          {item.travel_mode_from_prev === 'walking'
                            ? 'walk'
                            : item.travel_mode_from_prev || 'transit'}
                        </span>
                      </div>
                    )}
                    <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-4 flex items-start justify-between gap-3">
                      <div className="flex items-start gap-3 min-w-0">
                        <span className="w-7 h-7 rounded-full bg-tealfold text-white flex items-center justify-center text-xs font-bold shrink-0 mt-0.5">
                          {idx + 1}
                        </span>
                        <div className="min-w-0 space-y-1">
                          <h2 className="text-sm sm:text-base font-bold">
                            {item.poi_name_snapshot}
                          </h2>
                          <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted dark:text-night-muted">
                            {item.start_time_local && (
                              <span className="font-semibold text-ink dark:text-night-ink">
                                {formatTimeShort(item.start_time_local)}
                                {item.end_time_local
                                  ? `–${formatTimeShort(item.end_time_local)}`
                                  : ''}
                              </span>
                            )}
                            <span className="px-2 py-0.5 rounded-md bg-paper dark:bg-night border border-stoneLine dark:border-night-border capitalize">
                              {item.category_snapshot.replace(/_/g, ' ')}
                            </span>
                            <span className="px-2 py-0.5 rounded-md bg-paper dark:bg-night border border-stoneLine dark:border-night-border capitalize">
                              {item.indoor_outdoor_snap}
                            </span>
                          </div>
                        </div>
                      </div>
                      <a
                        href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
                          `${item.lat_snapshot},${item.lon_snapshot}`
                        )}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline shrink-0 py-1"
                      >
                        Maps
                        <ExternalLink className="w-3.5 h-3.5" />
                      </a>
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="lg:col-span-5 lg:sticky lg:top-24">
              <DayRouteMap
                days={shared.days}
                selectedDayIndex={activeDay.day_index}
                onSelectDay={setSelectedDayIndex}
                compact
              />
            </div>
          </div>
        )}

        <footer className="pt-6 border-t border-stoneLine dark:border-night-border text-xs text-muted dark:text-night-muted text-center">
          {shared.attribution}
        </footer>
      </main>

      {/* Remix Bottom Sheet / Modal */}
      {remixOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/50 backdrop-blur-xs p-0 md:p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="remix-sheet-title"
        >
          <form
            onSubmit={handleRemixSubmit}
            className="w-full md:max-w-md rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] md:p-6 space-y-4"
          >
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 id="remix-sheet-title" className="text-base font-bold">
                  Remix for your dates
                </h2>
                <p className="text-xs text-muted dark:text-night-muted">
                  Re-solves {shared.destination.name} with fresh weather for your dates.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setRemixOpen(false)}
                aria-label="Close"
                className="p-2 rounded-xl text-muted hover:text-ink dark:hover:text-night-ink"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {remixError && (
              <p className="text-xs text-terracotta dark:text-terracotta-bright">
                {remixError}
              </p>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-muted dark:text-night-muted mb-1">
                  Start date
                </label>
                <input
                  type="date"
                  required
                  value={remixStart}
                  onChange={(e) => setRemixStart(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[44px]"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-muted dark:text-night-muted mb-1">
                  End date
                </label>
                <input
                  type="date"
                  required
                  min={remixStart}
                  value={remixEnd}
                  onChange={(e) => setRemixEnd(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[44px]"
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-muted dark:text-night-muted">
                Pace
              </span>
              <div className="grid grid-cols-3 gap-2">
                {(['relaxed', 'balanced', 'packed'] as const).map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => setRemixPace(p)}
                    className={`py-2.5 rounded-xl border text-xs font-semibold capitalize transition min-h-[42px] ${
                      remixPace === p
                        ? 'border-tealfold bg-tealfold/10 text-tealfold dark:border-tealfold-bright dark:text-tealfold-bright'
                        : 'border-stoneLine dark:border-night-border bg-paper dark:bg-night'
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="submit"
              disabled={remixBusy}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-60 text-white font-bold py-3.5 px-4 text-sm transition min-h-[48px]"
            >
              {remixBusy ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Building your remix…
                </>
              ) : (
                <>
                  <GitFork className="w-4 h-4" />
                  Create my itinerary
                </>
              )}
            </button>
          </form>
        </div>
      )}
    </div>
  );
};
