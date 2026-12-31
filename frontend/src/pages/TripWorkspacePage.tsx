import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  Check,
  CheckCircle2,
  CloudRain,
  CloudSun,
  ExternalLink,
  Footprints,
  Image,
  Lock,
  Plus,
  RefreshCw,
  Share2,
  SkipForward,
  Sun,
  TrainFront,
  Trash2,
  Unlock,
  WifiOff,
} from 'lucide-react';
import {
  addChecklistItem,
  deleteChecklistItem,
  extractErrorMessage,
  getTrip,
  patchChecklistItem,
  patchTrip,
  patchTripItem,
  replayPendingOps,
  syncTripWeather,
} from '../services/api';
import { offlineStore } from '../services/offlineStore';
import { DayRouteMap } from '../components/DayRouteMap';
import { WeatherSwapSheet } from '../components/WeatherSwapSheet';
import { DayCardModal } from '../components/DayCardModal';
import { ShareSheet } from '../components/ShareSheet';
import type {
  ItemStatus,
  TripDayResponse,
  TripDetailResponse,
  TripItemResponse,
  WeatherSwapDiffItem,
} from '../types';

type WorkspaceTab = 'itinerary' | 'map' | 'prep';

function formatDayChipDate(iso: string): string {
  const p = iso.split('-').map(Number);
  if (p.length !== 3) return iso;
  return new Date(p[0], p[1] - 1, p[2]).toLocaleDateString('en-US', {
    weekday: 'short',
    day: 'numeric',
  });
}

function formatDateSpan(start: string, end: string): string {
  const fmt = (iso: string) => {
    const p = iso.split('-').map(Number);
    if (p.length !== 3) return iso;
    return new Date(p[0], p[1] - 1, p[2]).toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
    });
  };
  return `${fmt(start)} – ${fmt(end)}`;
}

function formatTimeShort(raw: string | null): string {
  return raw ? raw.slice(0, 5) : '';
}

function formatLegLabel(sec: number | null, mode: string | null): string | null {
  if (!sec || sec <= 0) return null;
  const mins = Math.max(1, Math.round(sec / 60));
  const m = (mode || 'walk').toLowerCase();
  const modeLabel = m === 'walking' ? 'walk' : m;
  return `${mins} min ${modeLabel}`;
}

export const TripWorkspacePage: React.FC = () => {
  const { id } = useParams<{ id: string }>();

  const [trip, setTrip] = useState<TripDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [isOffline, setIsOffline] = useState<boolean>(
    typeof navigator !== 'undefined' ? !navigator.onLine : false
  );
  const [hasPendingSync, setHasPendingSync] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>('itinerary');
  const [selectedDayIndex, setSelectedDayIndex] = useState<number>(0);
  const [highlightedStopKey, setHighlightedStopKey] = useState<string | null>(null);

  // Inline title edit
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');

  // Sheets & modals
  const [swapPreview, setSwapPreview] = useState<WeatherSwapDiffItem[]>([]);
  const [swapSheetOpen, setSwapSheetOpen] = useState(false);
  const [weatherSyncing, setWeatherSyncing] = useState(false);
  const [applyingSwap, setApplyingSwap] = useState(false);
  const [shareSheetOpen, setShareSheetOpen] = useState(false);
  const [updatingShare, setUpdatingShare] = useState(false);
  const [dayCardOpen, setDayCardOpen] = useState(false);

  // Checklist input & item note editing
  const [newChecklistLabel, setNewChecklistLabel] = useState('');
  const [noteDrafts, setNoteDrafts] = useState<Record<string, string>>({});
  const [busyItemId, setBusyItemId] = useState<string | null>(null);

  const loadTrip = useCallback(async () => {
    if (!id) return;
    setLoading(true);
    setErrorMsg(null);

    // 1. Hydrate immediately from IndexedDB for instant offline-first render
    const cached = await offlineStore.getTrip(id);
    if (cached) {
      setTrip(cached.trip);
      setTitleDraft(cached.trip.title);
      setSwapPreview(cached.trip.weather_swap_preview || []);
      setHasPendingSync(cached.syncStatus === 'pending');
      setLoading(false);
    }

    // 2. Replay pending offline edits & refresh from API if online
    try {
      const replayed = await replayPendingOps(id);
      if (replayed) {
        setHasPendingSync(false);
      }
      const fresh = await getTrip(id);
      setTrip(fresh);
      setTitleDraft(fresh.title);
      if (fresh.weather_swap_preview?.length) {
        setSwapPreview(fresh.weather_swap_preview);
      }
      setIsOffline(false);
    } catch (err) {
      if (!cached) {
        setErrorMsg(extractErrorMessage(err, 'Could not find this trip.'));
      } else {
        setIsOffline(true);
      }
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    void loadTrip();
  }, [loadTrip]);

  useEffect(() => {
    const onOnline = () => {
      setIsOffline(false);
      void loadTrip();
    };
    const onOffline = () => setIsOffline(true);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, [loadTrip]);

  const activeDay: TripDayResponse | null = useMemo(() => {
    if (!trip || trip.days.length === 0) return null;
    return (
      trip.days.find((d) => d.day_index === selectedDayIndex) ?? trip.days[0]
    );
  }, [trip, selectedDayIndex]);

  const hasLockedStops = useMemo(() => {
    if (!trip) return false;
    return trip.days.some((d) => d.items.some((it) => it.is_locked));
  }, [trip]);

  const handleSaveTitle = async () => {
    setEditingTitle(false);
    if (!trip) return;
    const trimmed = titleDraft.trim();
    if (!trimmed || trimmed === trip.title) {
      setTitleDraft(trip.title);
      return;
    }
    try {
      const updated = await patchTrip(trip.id, {
        title: trimmed,
        client_rev: trip.client_rev,
      });
      setTrip(updated);
      setTitleDraft(updated.title);
    } catch (err) {
      setTitleDraft(trip.title);
      setErrorMsg(extractErrorMessage(err, 'Could not rename trip.'));
    }
  };

  const handleTogglePublicShare = async (enabled: boolean) => {
    if (!trip) return;
    setUpdatingShare(true);
    try {
      const updated = await patchTrip(trip.id, {
        is_public_share: enabled,
        client_rev: trip.client_rev,
      });
      setTrip(updated);
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not update share settings.'));
    } finally {
      setUpdatingShare(false);
    }
  };

  const handleCheckWeather = async () => {
    if (!trip) return;
    setWeatherSyncing(true);
    setErrorMsg(null);
    try {
      const res = await syncTripWeather(trip.id, false);
      setTrip(res.trip);
      setSwapPreview(res.swap_diff || []);
      setSwapSheetOpen(true);
    } catch (err) {
      setErrorMsg(
        extractErrorMessage(err, 'Weather refresh requires an internet connection.')
      );
    } finally {
      setWeatherSyncing(false);
    }
  };

  const handleApplySwap = async () => {
    if (!trip) return;
    setApplyingSwap(true);
    try {
      const res = await syncTripWeather(trip.id, true);
      setTrip(res.trip);
      setSwapPreview([]);
      setSwapSheetOpen(false);
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not apply weather swap.'));
    } finally {
      setApplyingSwap(false);
    }
  };

  const updateItemLocal = (
    current: TripDetailResponse,
    itemId: string,
    updater: (it: TripItemResponse) => TripItemResponse
  ): TripDetailResponse => ({
    ...current,
    days: current.days.map((d) => ({
      ...d,
      items: d.items.map((it) => (it.id === itemId ? updater(it) : it)),
    })),
  });

  const handlePatchItem = async (
    item: TripItemResponse,
    patch: { is_locked?: boolean; status?: ItemStatus; user_note?: string; position?: number }
  ) => {
    if (!trip) return;
    setBusyItemId(item.id);

    // Optimistic update for lock/status/note
    if (patch.position === undefined) {
      const optimistic = updateItemLocal(trip, item.id, (it) => ({
        ...it,
        is_locked: patch.is_locked ?? it.is_locked,
        status: patch.status ?? it.status,
        user_note: patch.user_note !== undefined ? patch.user_note : it.user_note,
      }));
      setTrip(optimistic);

      if (!navigator.onLine) {
        await offlineStore.saveTrip(optimistic, 'pending');
        await offlineStore.queueOp({
          id: `item-${item.id}-${Date.now()}`,
          tripId: trip.id,
          kind: 'patch_item',
          itemId: item.id,
          patch,
          createdAt: new Date().toISOString(),
        });
        setHasPendingSync(true);
        setBusyItemId(null);
        return;
      }
    }

    try {
      await patchTripItem(trip.id, item.id, patch);
      const refreshed = await getTrip(trip.id);
      setTrip(refreshed);
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not update stop.'));
    } finally {
      setBusyItemId(null);
    }
  };

  const handleAddChecklist = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!trip) return;
    const label = newChecklistLabel.trim();
    if (!label) return;
    setNewChecklistLabel('');

    if (!navigator.onLine) {
      const tempId = `local-${Date.now()}`;
      const nextTrip: TripDetailResponse = {
        ...trip,
        checklist_items: [
          ...trip.checklist_items,
          {
            id: tempId,
            trip_id: trip.id,
            label,
            source: 'user',
            is_done: false,
            updated_at: new Date().toISOString(),
          },
        ],
      };
      setTrip(nextTrip);
      await offlineStore.saveTrip(nextTrip, 'pending');
      await offlineStore.queueOp({
        id: `add-cl-${Date.now()}`,
        tripId: trip.id,
        kind: 'add_checklist',
        tempId,
        label,
        createdAt: new Date().toISOString(),
      });
      setHasPendingSync(true);
      return;
    }

    try {
      const created = await addChecklistItem(trip.id, { label, is_done: false });
      const nextTrip: TripDetailResponse = {
        ...trip,
        checklist_items: [...trip.checklist_items, created],
      };
      setTrip(nextTrip);
      await offlineStore.saveTrip(nextTrip, 'synced');
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not add checklist item.'));
    }
  };

  const handleToggleChecklist = async (itemId: string, nextDone: boolean) => {
    if (!trip) return;
    const optimistic: TripDetailResponse = {
      ...trip,
      checklist_items: trip.checklist_items.map((ci) =>
        ci.id === itemId ? { ...ci, is_done: nextDone } : ci
      ),
    };
    setTrip(optimistic);

    if (!navigator.onLine) {
      await offlineStore.saveTrip(optimistic, 'pending');
      await offlineStore.queueOp({
        id: `cl-${itemId}-${Date.now()}`,
        tripId: trip.id,
        kind: 'patch_checklist',
        itemId,
        patch: { is_done: nextDone },
        createdAt: new Date().toISOString(),
      });
      setHasPendingSync(true);
      return;
    }

    try {
      await patchChecklistItem(trip.id, itemId, { is_done: nextDone });
      await offlineStore.saveTrip(optimistic, 'synced');
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not update checklist item.'));
    }
  };

  const handleDeleteChecklist = async (itemId: string) => {
    if (!trip) return;
    const optimistic: TripDetailResponse = {
      ...trip,
      checklist_items: trip.checklist_items.filter((ci) => ci.id !== itemId),
    };
    setTrip(optimistic);

    if (!navigator.onLine) {
      await offlineStore.saveTrip(optimistic, 'pending');
      await offlineStore.queueOp({
        id: `del-cl-${itemId}-${Date.now()}`,
        tripId: trip.id,
        kind: 'delete_checklist',
        itemId,
        createdAt: new Date().toISOString(),
      });
      setHasPendingSync(true);
      return;
    }

    try {
      await deleteChecklistItem(trip.id, itemId);
      await offlineStore.saveTrip(optimistic, 'synced');
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not remove checklist item.'));
    }
  };

  if (loading && !trip) {
    return (
      <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8 space-y-4">
        <div className="h-12 w-64 rounded-xl bg-surface dark:bg-night-surface animate-pulse" />
        <div className="h-64 rounded-2xl bg-surface dark:bg-night-surface animate-pulse" />
      </div>
    );
  }

  if (!trip) {
    return (
      <div className="max-w-lg mx-auto px-4 py-16 text-center space-y-4">
        <h1 className="text-xl font-bold text-ink dark:text-night-ink">
          Trip not found
        </h1>
        <p className="text-sm text-muted dark:text-night-muted">
          {errorMsg || 'This trip may have been deleted or belongs to another account.'}
        </p>
        <Link
          to="/trips"
          className="inline-flex items-center gap-2 rounded-xl bg-tealfold text-white font-semibold px-5 py-3 text-sm"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Trips
        </Link>
      </div>
    );
  }

  const indoorPct = activeDay
    ? Math.round(
        (Number(activeDay.indoor_ratio ?? activeDay.metrics?.indoor_ratio ?? 0.5) || 0) *
          100
      )
    : 50;

  return (
    <div className="max-w-7xl mx-auto">
      {/* Sticky Compact Header */}
      <header className="sticky top-0 z-20 bg-paper/95 dark:bg-night/95 backdrop-blur-md border-b border-stoneLine dark:border-night-border px-4 sm:px-6 py-3 pt-safe">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <Link
              to="/trips"
              aria-label="Back to Trips"
              className="p-2 -ml-2 rounded-xl text-muted hover:text-ink dark:hover:text-night-ink hover:bg-surface dark:hover:bg-night-surface transition shrink-0 min-h-[44px] min-w-[44px] flex items-center justify-center"
            >
              <ArrowLeft className="w-5 h-5" />
            </Link>

            <div className="min-w-0 flex-1">
              {editingTitle ? (
                <input
                  type="text"
                  autoFocus
                  value={titleDraft}
                  onChange={(e) => setTitleDraft(e.target.value)}
                  onBlur={handleSaveTitle}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleSaveTitle();
                    if (e.key === 'Escape') {
                      setTitleDraft(trip.title);
                      setEditingTitle(false);
                    }
                  }}
                  className="w-full max-w-sm rounded-lg border border-tealfold bg-surface dark:bg-night-surface px-2.5 py-1 text-base font-bold text-ink dark:text-night-ink focus:outline-none"
                />
              ) : (
                <button
                  type="button"
                  onClick={() => setEditingTitle(true)}
                  title="Tap to rename trip"
                  className="text-left text-base sm:text-lg font-extrabold text-ink dark:text-night-ink truncate block max-w-full hover:text-tealfold dark:hover:text-tealfold-bright transition"
                >
                  {trip.title}
                </button>
              )}
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted dark:text-night-muted">
                <span>{formatDateSpan(trip.start_date, trip.end_date)}</span>
                <span>·</span>
                <span
                  className={`inline-flex items-center gap-1 font-medium ${
                    isOffline
                      ? 'text-terracotta dark:text-terracotta-bright'
                      : 'text-tealfold dark:text-tealfold-bright'
                  }`}
                >
                  {isOffline && <WifiOff className="w-3 h-3" />}
                  {isOffline
                    ? 'Offline mode'
                    : hasPendingSync
                      ? 'Syncing edits…'
                      : 'Saved offline'}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={weatherSyncing}
              onClick={handleCheckWeather}
              className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-surface dark:bg-night-surface hover:border-tealfold px-3 py-2 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright ${
                  weatherSyncing ? 'animate-spin' : ''
                }`}
              />
              <span className="hidden sm:inline">Check Weather</span>
              <span className="sm:hidden">Weather</span>
            </button>

            <button
              type="button"
              onClick={() => setShareSheetOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-3.5 py-2 text-xs transition min-h-[42px]"
            >
              <Share2 className="w-3.5 h-3.5" />
              Share
            </button>
          </div>
        </div>

        {/* Segmented Control */}
        <div className="mt-3 grid grid-cols-3 max-w-md rounded-xl bg-surface dark:bg-night-surface p-1 border border-stoneLine dark:border-night-border">
          {(
            [
              { id: 'itinerary', label: 'Itinerary' },
              { id: 'map', label: 'Map' },
              { id: 'prep', label: 'Prep' },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`py-2 rounded-lg text-xs sm:text-sm font-semibold transition min-h-[38px] ${
                activeTab === t.id
                  ? 'bg-tealfold text-white shadow-sm'
                  : 'text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>

      <div className="px-4 sm:px-6 py-5 space-y-5">
        {errorMsg && (
          <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/15 border border-terracotta/30 px-4 py-3 text-sm text-terracotta dark:text-terracotta-bright flex items-center justify-between gap-2">
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => setErrorMsg(null)}
              className="text-xs font-bold underline"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Weather Swap Suggestion Banner */}
        {swapPreview.length > 0 && (
          <div className="rounded-2xl bg-terracotta-soft dark:bg-terracotta/20 border border-terracotta/30 px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-2.5 min-w-0">
              <CloudRain className="w-5 h-5 text-terracotta dark:text-terracotta-bright shrink-0 mt-0.5" />
              <div className="min-w-0">
                <p className="text-sm font-bold text-ink dark:text-night-ink">
                  Better weather alignment available
                </p>
                <p className="text-xs text-muted dark:text-night-muted">
                  {swapPreview[0].note}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setSwapSheetOpen(true)}
              className="rounded-xl bg-terracotta hover:bg-terracotta/90 text-white font-semibold px-4 py-2 text-xs transition min-h-[40px]"
            >
              Review swap
            </button>
          </div>
        )}

        {/* Day Selector Strip (shown on Itinerary & Map tabs) */}
        {activeTab !== 'prep' && trip.days.length > 0 && (
          <div
            className="flex gap-2.5 overflow-x-auto no-scrollbar pb-1"
            role="tablist"
            aria-label="Trip days"
          >
            {trip.days.map((day) => {
              const selected = day.day_index === (activeDay?.day_index ?? 0);
              const w = day.weather_summary_json;
              const isRain = Boolean(w?.is_rain_heavy);
              const tempLabel =
                w?.temp_max_c != null ? `${Math.round(w.temp_max_c)}°C` : null;

              return (
                <button
                  key={day.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => {
                    setSelectedDayIndex(day.day_index);
                    setHighlightedStopKey(null);
                  }}
                  className={`shrink-0 rounded-2xl border px-3.5 py-2.5 text-left transition min-w-[138px] ${
                    selected
                      ? 'bg-tealfold text-white border-tealfold shadow-sm'
                      : 'bg-surface dark:bg-night-surface border-stoneLine dark:border-night-border text-ink dark:text-night-ink hover:border-tealfold/60'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold">
                      Day {day.day_index + 1} · {formatDayChipDate(day.trip_date)}
                    </span>
                    {tempLabel && (
                      <span
                        className={`inline-flex items-center gap-0.5 text-[11px] font-semibold ${
                          selected
                            ? 'text-white/90'
                            : isRain
                              ? 'text-terracotta dark:text-terracotta-bright'
                              : 'text-muted dark:text-night-muted'
                        }`}
                      >
                        {isRain ? (
                          <CloudRain className="w-3 h-3" />
                        ) : (
                          <Sun className="w-3 h-3" />
                        )}
                        {tempLabel}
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
        )}

        {/* TAB: ITINERARY (Split-pane on >= lg, stacked on mobile/tablet) */}
        {activeTab === 'itinerary' && activeDay && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7 space-y-4">
              {/* Day Summary Strip */}
              <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-bold text-ink dark:text-night-ink">
                      Day {activeDay.day_index + 1}
                      {activeDay.area_label ? ` · ${activeDay.area_label}` : ''}
                    </h2>
                    {activeDay.weather_summary_json?.weather_badge && (
                      <span
                        className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                          activeDay.weather_summary_json.is_rain_heavy ||
                          activeDay.weather_summary_json.is_extreme_heat
                            ? 'bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright'
                            : 'bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright'
                        }`}
                      >
                        <CloudSun className="w-3 h-3" />
                        {activeDay.weather_summary_json.weather_badge}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-muted dark:text-night-muted">
                    {activeDay.metrics?.stop_count ?? activeDay.items.length} stops ·{' '}
                    {(activeDay.metrics?.total_distance_km ?? 0).toFixed(1)} km ·{' '}
                    {Math.round(activeDay.metrics?.total_travel_min ?? 0)} min travel ·{' '}
                    {indoorPct}% indoor
                  </p>
                  {activeDay.weather_swap_note && (
                    <p className="text-xs text-tealfold dark:text-tealfold-bright font-medium pt-0.5">
                      {activeDay.weather_swap_note}
                    </p>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => setDayCardOpen(true)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-3.5 py-2 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[40px]"
                >
                  <Image className="w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright" />
                  Day Card
                </button>
              </div>

              {/* Stop List */}
              <div className="space-y-3">
                {activeDay.items.map((item, idx) => {
                  const legText =
                    idx > 0
                      ? formatLegLabel(
                          item.travel_from_prev_sec,
                          item.travel_mode_from_prev
                        )
                      : null;
                  const isSkipped = item.status === 'skipped';
                  const isVisited = item.status === 'visited';
                  const noteValue =
                    noteDrafts[item.id] !== undefined
                      ? noteDrafts[item.id]
                      : item.user_note || '';
                  const stopKey = `${activeDay.day_index}-${item.id}`;

                  return (
                    <div key={item.id} className="space-y-2">
                      {legText && (
                        <div className="flex items-center gap-2 pl-5 text-xs text-muted dark:text-night-muted">
                          <span className="w-px h-4 bg-stoneLine dark:bg-night-border" />
                          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border font-medium">
                            {(item.travel_mode_from_prev || '').toLowerCase() ===
                            'walking' ? (
                              <Footprints className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                            ) : (
                              <TrainFront className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                            )}
                            {legText}
                          </span>
                        </div>
                      )}

                      <article
                        onMouseEnter={() => setHighlightedStopKey(stopKey)}
                        className={`rounded-2xl bg-surface dark:bg-night-surface border shadow-card p-4 transition ${
                          isSkipped
                            ? 'opacity-60 border-stoneLine dark:border-night-border'
                            : item.is_locked
                              ? 'border-terracotta/50 dark:border-terracotta-bright/50'
                              : 'border-stoneLine dark:border-night-border'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex items-start gap-3 min-w-0">
                            <span
                              className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold shrink-0 mt-0.5 ${
                                isVisited
                                  ? 'bg-emerald-600 text-white'
                                  : item.is_locked
                                    ? 'bg-terracotta text-white'
                                    : 'bg-tealfold text-white'
                              }`}
                            >
                              {isVisited ? <Check className="w-4 h-4" /> : idx + 1}
                            </span>

                            <div className="min-w-0 space-y-1">
                              <h3
                                className={`text-sm sm:text-base font-bold text-ink dark:text-night-ink leading-snug ${
                                  isSkipped ? 'line-through' : ''
                                }`}
                              >
                                {item.poi_name_snapshot}
                              </h3>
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

                          {/* Reorder & Maps Links */}
                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              disabled={idx === 0 || busyItemId === item.id || isOffline}
                              onClick={() =>
                                handlePatchItem(item, { position: idx - 1 })
                              }
                              aria-label={`Move ${item.poi_name_snapshot} up`}
                              className="p-2 rounded-lg text-muted hover:text-ink dark:hover:text-night-ink hover:bg-paper dark:hover:bg-night disabled:opacity-30 transition min-h-[38px] min-w-[38px] flex items-center justify-center"
                            >
                              <ArrowUp className="w-4 h-4" />
                            </button>
                            <button
                              type="button"
                              disabled={
                                idx === activeDay.items.length - 1 ||
                                busyItemId === item.id ||
                                isOffline
                              }
                              onClick={() =>
                                handlePatchItem(item, { position: idx + 1 })
                              }
                              aria-label={`Move ${item.poi_name_snapshot} down`}
                              className="p-2 rounded-lg text-muted hover:text-ink dark:hover:text-night-ink hover:bg-paper dark:hover:bg-night disabled:opacity-30 transition min-h-[38px] min-w-[38px] flex items-center justify-center"
                            >
                              <ArrowDown className="w-4 h-4" />
                            </button>
                          </div>
                        </div>

                        {/* Quick Action Row */}
                        <div className="mt-3 pt-3 border-t border-stoneLine/70 dark:border-night-border/70 flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() =>
                                handlePatchItem(item, {
                                  is_locked: !item.is_locked,
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition min-h-[36px] ${
                                item.is_locked
                                  ? 'bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright'
                                  : 'bg-paper dark:bg-night text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink'
                              }`}
                            >
                              {item.is_locked ? (
                                <Lock className="w-3.5 h-3.5" />
                              ) : (
                                <Unlock className="w-3.5 h-3.5" />
                              )}
                              {item.is_locked ? 'Locked' : 'Lock'}
                            </button>

                            <button
                              type="button"
                              onClick={() =>
                                handlePatchItem(item, {
                                  status: isVisited ? 'planned' : 'visited',
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition min-h-[36px] ${
                                isVisited
                                  ? 'bg-emerald-100 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300'
                                  : 'bg-paper dark:bg-night text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink'
                              }`}
                            >
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              {isVisited ? 'Visited' : 'Mark visited'}
                            </button>

                            <button
                              type="button"
                              onClick={() =>
                                handlePatchItem(item, {
                                  status: isSkipped ? 'planned' : 'skipped',
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition min-h-[36px] ${
                                isSkipped
                                  ? 'bg-stoneLine dark:bg-night-border text-ink dark:text-night-ink'
                                  : 'bg-paper dark:bg-night text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink'
                              }`}
                            >
                              <SkipForward className="w-3.5 h-3.5" />
                              {isSkipped ? 'Restore' : 'Skip'}
                            </button>
                          </div>

                          <a
                            href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
                              `${item.lat_snapshot},${item.lon_snapshot}`
                            )}`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline px-2 py-1.5"
                          >
                            Google Maps
                            <ExternalLink className="w-3.5 h-3.5" />
                          </a>
                        </div>

                        {/* Inline Private Note */}
                        <div className="mt-2.5">
                          <input
                            type="text"
                            placeholder="Add a private note (booking time, tip…)"
                            value={noteValue}
                            onChange={(e) =>
                              setNoteDrafts((prev) => ({
                                ...prev,
                                [item.id]: e.target.value,
                              }))
                            }
                            onBlur={() => {
                              const currentDraft = noteDrafts[item.id];
                              if (
                                currentDraft !== undefined &&
                                currentDraft !== (item.user_note || '')
                              ) {
                                void handlePatchItem(item, {
                                  user_note: currentDraft,
                                });
                              }
                            }}
                            className="w-full rounded-xl bg-paper dark:bg-night border border-transparent focus:border-tealfold px-3 py-2 text-xs text-ink dark:text-night-ink placeholder:text-muted/70 focus:outline-none"
                          />
                        </div>
                      </article>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Sticky Split-Pane Route Map on Desktop / iPad Landscape (>= lg) */}
            <div className="hidden lg:block lg:col-span-5 lg:sticky lg:top-36">
              <DayRouteMap
                days={trip.days}
                selectedDayIndex={activeDay.day_index}
                onSelectDay={setSelectedDayIndex}
                highlightedStopKey={highlightedStopKey}
                compact
              />
            </div>
          </div>
        )}

        {/* TAB: FULL MAP */}
        {activeTab === 'map' && activeDay && (
          <div className="max-w-4xl">
            <DayRouteMap
              days={trip.days}
              selectedDayIndex={activeDay.day_index}
              onSelectDay={setSelectedDayIndex}
              highlightedStopKey={highlightedStopKey}
            />
          </div>
        )}

        {/* TAB: PREP & CHECKLIST */}
        {activeTab === 'prep' && (
          <div className="max-w-3xl space-y-5">
            {/* Route & Weather Metrics */}
            <section className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-4 shadow-card">
                <p className="text-xs font-semibold text-muted dark:text-night-muted">
                  Route efficiency
                </p>
                <p className="text-2xl font-extrabold text-tealfold dark:text-tealfold-bright mt-1">
                  {trip.metrics?.route_efficiency_score ?? 0}
                  <span className="text-xs font-semibold text-muted">/100</span>
                </p>
              </div>
              <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-4 shadow-card">
                <p className="text-xs font-semibold text-muted dark:text-night-muted">
                  Total distance
                </p>
                <p className="text-2xl font-extrabold text-ink dark:text-night-ink mt-1">
                  {(trip.metrics?.total_distance_km ?? 0).toFixed(1)}
                  <span className="text-xs font-semibold text-muted"> km</span>
                </p>
              </div>
              <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-4 shadow-card">
                <p className="text-xs font-semibold text-muted dark:text-night-muted">
                  Outdoor days
                </p>
                <p className="text-2xl font-extrabold text-ink dark:text-night-ink mt-1">
                  {trip.metrics?.outdoor_days ?? 0}
                </p>
              </div>
              <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-4 shadow-card">
                <p className="text-xs font-semibold text-muted dark:text-night-muted">
                  Indoor days
                </p>
                <p className="text-2xl font-extrabold text-ink dark:text-night-ink mt-1">
                  {trip.metrics?.indoor_days ?? 0}
                </p>
              </div>
            </section>

            {/* Packing & Prep Checklist */}
            <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-4">
              <div>
                <h2 className="text-base font-bold text-ink dark:text-night-ink">
                  Packing &amp; Prep Checklist
                </h2>
                <p className="text-xs text-muted dark:text-night-muted">
                  Includes automatic weather-based packing prompts. Works offline and syncs when back online.
                </p>
              </div>

              <form onSubmit={handleAddChecklist} className="flex gap-2">
                <input
                  type="text"
                  value={newChecklistLabel}
                  onChange={(e) => setNewChecklistLabel(e.target.value)}
                  placeholder="Add an item (e.g., power adapter, transit card)…"
                  className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
                />
                <button
                  type="submit"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-4 py-2.5 text-sm transition min-h-[44px]"
                >
                  <Plus className="w-4 h-4" />
                  Add
                </button>
              </form>

              {trip.checklist_items.length === 0 ? (
                <p className="text-sm text-muted dark:text-night-muted py-4 text-center">
                  No checklist items yet. Add your first item above.
                </p>
              ) : (
                <ul className="divide-y divide-stoneLine/70 dark:divide-night-border/70">
                  {trip.checklist_items.map((item) => (
                    <li
                      key={item.id}
                      className="flex items-center justify-between gap-3 py-2.5"
                    >
                      <label className="flex items-center gap-3 flex-1 min-w-0 cursor-pointer min-h-[40px]">
                        <input
                          type="checkbox"
                          checked={item.is_done}
                          onChange={(e) =>
                            handleToggleChecklist(item.id, e.target.checked)
                          }
                          className="w-5 h-5 rounded border-stoneLine text-tealfold focus:ring-tealfold shrink-0"
                        />
                        <span
                          className={`text-sm truncate ${
                            item.is_done
                              ? 'line-through text-muted dark:text-night-muted'
                              : 'text-ink dark:text-night-ink font-medium'
                          }`}
                        >
                          {item.label}
                        </span>
                        {item.source === 'weather_auto' && (
                          <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wide px-2 py-0.5 rounded-full bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
                            Weather
                          </span>
                        )}
                      </label>
                      <button
                        type="button"
                        onClick={() => handleDeleteChecklist(item.id)}
                        aria-label={`Remove ${item.label}`}
                        className="p-2 rounded-lg text-muted hover:text-terracotta dark:hover:text-terracotta-bright transition"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        )}
      </div>

      {/* Modals & Sheets */}
      <WeatherSwapSheet
        isOpen={swapSheetOpen}
        swaps={swapPreview}
        isApplying={applyingSwap}
        hasLockedStops={hasLockedStops}
        onApply={handleApplySwap}
        onClose={() => setSwapSheetOpen(false)}
      />

      <ShareSheet
        isOpen={shareSheetOpen}
        trip={trip}
        isUpdatingShare={updatingShare}
        onTogglePublicShare={handleTogglePublicShare}
        onOpenDayCard={() => setDayCardOpen(true)}
        onClose={() => setShareSheetOpen(false)}
      />

      <DayCardModal
        isOpen={dayCardOpen}
        trip={trip}
        day={activeDay}
        onClose={() => setDayCardOpen(false)}
      />
    </div>
  );
};
