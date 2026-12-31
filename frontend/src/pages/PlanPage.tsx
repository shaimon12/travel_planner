import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Calendar,
  CloudRain,
  Compass,
  Footprints,
  Loader2,
  MapPin,
  Sun,
  TrainFront,
  Car,
  Shuffle,
  WifiOff,
} from 'lucide-react';
import {
  createTrip,
  extractErrorMessage,
  getDestination,
  listDestinations,
  withSlowRequestNotice,
} from '../services/api';
import { offlineStore } from '../services/offlineStore';
import { useAuth } from '../context/AuthContext';
import type {
  DestinationDetailResponse,
  DestinationListItem,
  IndoorBias,
  Pace,
  TransportMode,
} from '../types';

function addDaysIso(base: Date, days: number): string {
  const d = new Date(base);
  d.setDate(d.getDate() + days);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function diffDaysInclusive(startIso: string, endIso: string): number {
  const s = new Date(`${startIso}T00:00:00`);
  const e = new Date(`${endIso}T00:00:00`);
  return Math.round((e.getTime() - s.getTime()) / (1000 * 60 * 60 * 24)) + 1;
}

function formatCategoryLabel(cat: string): string {
  return cat
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

const PACE_OPTIONS: Array<{ value: Pace; label: string; hint: string }> = [
  { value: 'relaxed', label: 'Relaxed', hint: '~3 stops/day' },
  { value: 'balanced', label: 'Balanced', hint: '4–5 stops/day' },
  { value: 'packed', label: 'Packed', hint: '~6 stops/day' },
];

const TRANSPORT_OPTIONS: Array<{
  value: TransportMode;
  label: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { value: 'walking', label: 'Walking', icon: Footprints },
  { value: 'transit', label: 'Transit', icon: TrainFront },
  { value: 'driving', label: 'Driving', icon: Car },
  { value: 'mixed', label: 'Mixed', icon: Shuffle },
];

const INDOOR_OPTIONS: Array<{ value: IndoorBias; label: string }> = [
  { value: 'auto', label: 'Auto' },
  { value: 'more_indoor', label: 'More indoor' },
  { value: 'more_outdoor', label: 'More outdoor' },
];

export const PlanPage: React.FC = () => {
  const navigate = useNavigate();
  const { user, addGuestTripId } = useAuth();

  const today = useMemo(() => new Date(), []);
  const defaultStart = useMemo(() => addDaysIso(today, 2), [today]);
  const defaultEnd = useMemo(() => addDaysIso(today, 5), [today]);

  const [destinations, setDestinations] = useState<DestinationListItem[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>('');
  const [destinationDetail, setDestinationDetail] =
    useState<DestinationDetailResponse | null>(null);
  const [loadingDestinations, setLoadingDestinations] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [isOfflineFallback, setIsOfflineFallback] = useState(false);

  const [startDate, setStartDate] = useState(defaultStart);
  const [endDate, setEndDate] = useState(defaultEnd);
  const [pace, setPace] = useState<Pace>('balanced');
  const [transportMode, setTransportMode] = useState<TransportMode>('mixed');
  const [selectedInterests, setSelectedInterests] = useState<string[]>([]);
  const [indoorBias, setIndoorBias] = useState<IndoorBias>('auto');

  const [submitting, setSubmitting] = useState(false);
  const [slowNotice, setSlowNotice] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function loadCatalog() {
      setLoadingDestinations(true);
      setErrorMsg(null);
      try {
        const list = await withSlowRequestNotice(
          () => listDestinations(),
          (isSlow) => active && setSlowNotice(isSlow)
        );
        if (!active) return;
        setDestinations(list);
        setIsOfflineFallback(false);
        if (list.length > 0) {
          setSelectedSlug((prev) => prev || list[0].slug);
        }
      } catch (err) {
        if (!active) return;
        const cached = await offlineStore.getDestinations();
        if (cached.length > 0) {
          setDestinations(cached);
          setSelectedSlug((prev) => prev || cached[0].slug);
          setIsOfflineFallback(true);
        } else {
          setErrorMsg(
            extractErrorMessage(err, 'Could not load destinations right now.')
          );
        }
      } finally {
        if (active) setLoadingDestinations(false);
      }
    }
    void loadCatalog();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedSlug) return;
    let active = true;
    setSelectedInterests([]);
    async function loadDetail() {
      setLoadingDetail(true);
      try {
        const detail = await getDestination(selectedSlug);
        if (!active) return;
        setDestinationDetail(detail);
      } catch {
        if (!active) return;
        const cached = await offlineStore.getDestinationDetail(selectedSlug);
        setDestinationDetail(cached);
      } finally {
        if (active) setLoadingDetail(false);
      }
    }
    void loadDetail();
    return () => {
      active = false;
    };
  }, [selectedSlug]);

  const availableCategories = useMemo(() => {
    if (!destinationDetail?.category_counts) return [];
    return Object.entries(destinationDetail.category_counts)
      .filter(([, count]) => count > 0)
      .sort((a, b) => b[1] - a[1]);
  }, [destinationDetail]);

  const dayCount = useMemo(() => {
    if (!startDate || !endDate) return 0;
    return diffDaysInclusive(startDate, endDate);
  }, [startDate, endDate]);

  const dateValidationError = useMemo(() => {
    if (!startDate || !endDate) return 'Choose both start and end dates.';
    if (dayCount < 1) return 'End date must be on or after start date.';
    if (dayCount > 14) return 'Trips can be up to 14 days long.';
    return null;
  }, [startDate, endDate, dayCount]);

  const weatherPreviewToday = destinationDetail?.weather_preview?.[0] ?? null;

  const toggleInterest = (category: string) => {
    setSelectedInterests((prev) =>
      prev.includes(category)
        ? prev.filter((c) => c !== category)
        : [...prev, category]
    );
  };

  const handleStartDateChange = (newStart: string) => {
    setStartDate(newStart);
    if (!newStart) return;
    if (!endDate || diffDaysInclusive(newStart, endDate) < 1) {
      setEndDate(addDaysIso(new Date(`${newStart}T00:00:00`), 3));
    } else if (diffDaysInclusive(newStart, endDate) > 14) {
      setEndDate(addDaysIso(new Date(`${newStart}T00:00:00`), 13));
    }
  };

  const handleBuildItinerary = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedSlug || dateValidationError) return;

    setSubmitting(true);
    setErrorMsg(null);
    try {
      const trip = await withSlowRequestNotice(
        () =>
          createTrip({
            destination_slug: selectedSlug,
            start_date: startDate,
            end_date: endDate,
            pace,
            transport_mode: transportMode,
            apply_weather_swaps: true,
            preferences: {
              interests: selectedInterests,
              indoor_bias: indoorBias,
            },
          }),
        setSlowNotice
      );

      if (!user) {
        addGuestTripId(trip.id);
      }
      navigate(`/trips/${trip.id}`);
    } catch (err) {
      setErrorMsg(
        extractErrorMessage(
          err,
          'Could not build this itinerary. Please check your connection and try again.'
        )
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      {/* Compact Brand Header on Mobile */}
      <div className="flex items-center justify-between md:hidden">
        <div className="flex items-center gap-2.5">
          <img
            src="/icons/favicon.svg"
            alt="Dayfold"
            className="w-8 h-8 rounded-lg"
          />
          <span className="text-lg font-bold tracking-tight text-ink dark:text-night-ink">
            Dayfold
          </span>
        </div>
        {isOfflineFallback && (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright">
            <WifiOff className="w-3.5 h-3.5" />
            Offline
          </span>
        )}
      </div>

      {/* Editorial Hero */}
      <header className="space-y-2">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-ink dark:text-night-ink">
          Fold your days around weather &amp; walk time.
        </h1>
        <p className="text-sm sm:text-base text-muted dark:text-night-muted max-w-2xl">
          Pick a city and dates. Dayfold groups nearby places into walkable daily loops, aligns indoor stops with rain or heat, and saves everything offline.
        </p>
      </header>

      {slowNotice && (
        <div className="rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 border border-tealfold/20 px-4 py-3 text-sm font-medium text-tealfold dark:text-tealfold-bright flex items-center gap-2.5">
          <Loader2 className="w-4 h-4 animate-spin shrink-0" />
          Waking up planner… this only takes a few seconds.
        </div>
      )}

      {errorMsg && (
        <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/15 border border-terracotta/30 px-4 py-3 text-sm text-terracotta dark:text-terracotta-bright">
          {errorMsg}
        </div>
      )}

      <form onSubmit={handleBuildItinerary} className="space-y-6">
        {/* Step 1: Choose City */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold uppercase tracking-wider text-muted dark:text-night-muted">
              1. Destination
            </h2>
            {weatherPreviewToday && !loadingDetail && (
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border text-ink dark:text-night-ink">
                {weatherPreviewToday.is_rain_heavy ? (
                  <CloudRain className="w-3.5 h-3.5 text-terracotta dark:text-terracotta-bright" />
                ) : (
                  <Sun className="w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright" />
                )}
                {weatherPreviewToday.weather_badge ||
                  `${Math.round(weatherPreviewToday.temp_max_c ?? 20)}°C`}
              </span>
            )}
          </div>

          {loadingDestinations ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              {Array.from({ length: 5 }).map((_, i) => (
                <div
                  key={i}
                  className="h-24 rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border animate-pulse"
                />
              ))}
            </div>
          ) : destinations.length === 0 ? (
            <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-6 text-center text-sm text-muted dark:text-night-muted">
              No destinations available yet. Check your connection and refresh.
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              {destinations.map((dest) => {
                const selected = dest.slug === selectedSlug;
                return (
                  <button
                    key={dest.slug}
                    type="button"
                    onClick={() => setSelectedSlug(dest.slug)}
                    className={`text-left rounded-2xl p-3.5 border transition shadow-card min-h-[88px] flex flex-col justify-between ${
                      selected
                        ? 'bg-tealfold text-white border-tealfold dark:bg-tealfold dark:border-tealfold-bright ring-2 ring-tealfold/25'
                        : 'bg-surface dark:bg-night-surface border-stoneLine dark:border-night-border hover:border-tealfold/60 text-ink dark:text-night-ink'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-1">
                      <span className="font-bold text-base leading-tight">
                        {dest.name}
                      </span>
                      <span
                        className={`text-[11px] font-semibold px-1.5 py-0.5 rounded-md ${
                          selected
                            ? 'bg-white/20 text-white'
                            : 'bg-paper dark:bg-night text-muted dark:text-night-muted'
                        }`}
                      >
                        {dest.country_code}
                      </span>
                    </div>
                    <div
                      className={`text-xs flex items-center gap-1 mt-2 ${
                        selected
                          ? 'text-white/85'
                          : 'text-muted dark:text-night-muted'
                      }`}
                    >
                      <MapPin className="w-3.5 h-3.5 shrink-0" />
                      <span>{dest.poi_count} places</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Step 2: Dates & Rhythm */}
        <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-4 sm:p-6 space-y-5">
          {/* Dates */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <label className="text-sm font-bold text-ink dark:text-night-ink flex items-center gap-2">
                <Calendar className="w-4 h-4 text-tealfold dark:text-tealfold-bright" />
                Trip dates
              </label>
              {dayCount >= 1 && dayCount <= 14 && (
                <span className="text-xs font-semibold text-tealfold dark:text-tealfold-bright">
                  {dayCount} {dayCount === 1 ? 'day' : 'days'}
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label
                  htmlFor="start-date"
                  className="block text-xs font-medium text-muted dark:text-night-muted mb-1"
                >
                  Start date
                </label>
                <input
                  id="start-date"
                  type="date"
                  required
                  value={startDate}
                  onChange={(e) => handleStartDateChange(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
                />
              </div>
              <div>
                <label
                  htmlFor="end-date"
                  className="block text-xs font-medium text-muted dark:text-night-muted mb-1"
                >
                  End date (max 14 days)
                </label>
                <input
                  id="end-date"
                  type="date"
                  required
                  min={startDate}
                  max={
                    startDate
                      ? addDaysIso(new Date(`${startDate}T00:00:00`), 13)
                      : undefined
                  }
                  value={endDate}
                  onChange={(e) => setEndDate(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
                />
              </div>
            </div>
            {dateValidationError && (
              <p className="text-xs text-terracotta dark:text-terracotta-bright">
                {dateValidationError}
              </p>
            )}
          </div>

          {/* Pace */}
          <div className="space-y-2">
            <span className="block text-sm font-bold text-ink dark:text-night-ink">
              Daily pace
            </span>
            <div className="grid grid-cols-3 gap-2">
              {PACE_OPTIONS.map((opt) => {
                const active = pace === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setPace(opt.value)}
                    className={`rounded-xl border px-3 py-2.5 text-center transition min-h-[54px] ${
                      active
                        ? 'border-tealfold bg-tealfold/10 text-tealfold dark:border-tealfold-bright dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                        : 'border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink hover:border-tealfold/50'
                    }`}
                  >
                    <p className="text-sm font-semibold">{opt.label}</p>
                    <p className="text-[11px] opacity-75">{opt.hint}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Transport Mode */}
          <div className="space-y-2">
            <span className="block text-sm font-bold text-ink dark:text-night-ink">
              Getting around
            </span>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {TRANSPORT_OPTIONS.map(({ value, label, icon: Icon }) => {
                const active = transportMode === value;
                return (
                  <button
                    key={value}
                    type="button"
                    onClick={() => setTransportMode(value)}
                    className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-semibold transition min-h-[44px] ${
                      active
                        ? 'border-tealfold bg-tealfold/10 text-tealfold dark:border-tealfold-bright dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                        : 'border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink hover:border-tealfold/50'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Dynamic City Interests */}
          {availableCategories.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold text-ink dark:text-night-ink">
                  Focus areas{' '}
                  <span className="font-normal text-muted dark:text-night-muted">
                    (optional)
                  </span>
                </span>
                {selectedInterests.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedInterests([])}
                    className="text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline"
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {availableCategories.map(([category, count]) => {
                  const active = selectedInterests.includes(category);
                  return (
                    <button
                      key={category}
                      type="button"
                      onClick={() => toggleInterest(category)}
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-semibold transition min-h-[38px] ${
                        active
                          ? 'bg-tealfold text-white border-tealfold'
                          : 'bg-paper dark:bg-night border-stoneLine dark:border-night-border text-ink dark:text-night-ink hover:border-tealfold/60'
                      }`}
                    >
                      <span>{formatCategoryLabel(category)}</span>
                      <span
                        className={`text-[11px] ${
                          active
                            ? 'text-white/80'
                            : 'text-muted dark:text-night-muted'
                        }`}
                      >
                        {count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Indoor / Outdoor Preference */}
          <div className="space-y-2">
            <span className="block text-sm font-bold text-ink dark:text-night-ink">
              Indoor / outdoor balance
            </span>
            <div className="grid grid-cols-3 gap-2">
              {INDOOR_OPTIONS.map((opt) => {
                const active = indoorBias === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setIndoorBias(opt.value)}
                    className={`rounded-xl border px-3 py-2.5 text-xs sm:text-sm font-semibold transition min-h-[44px] ${
                      active
                        ? 'border-tealfold bg-tealfold/10 text-tealfold dark:border-tealfold-bright dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                        : 'border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink hover:border-tealfold/50'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Primary CTA */}
          <div className="pt-2">
            <button
              type="submit"
              disabled={
                submitting ||
                !selectedSlug ||
                Boolean(dateValidationError) ||
                loadingDestinations
              }
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-bold py-3.5 px-6 text-base transition shadow-sm min-h-[52px]"
            >
              {submitting ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Building itinerary…
                </>
              ) : (
                <>
                  <Compass className="w-5 h-5" />
                  Build Itinerary
                </>
              )}
            </button>
            <p className="text-[11px] text-center text-muted dark:text-night-muted mt-2.5">
              No account needed to plan. Saved locally for offline access immediately.
            </p>
          </div>
        </section>
      </form>
    </div>
  );
};
