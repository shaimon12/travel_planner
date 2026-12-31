import React, {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { ExternalLink, Lock, MapPin, Navigation, X } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import {
  DAY_COLORS,
  OfflineRouteSvg,
  type FallbackReason,
  type RouteMapDay,
  type RouteMapStop,
  type RouteStopEntry,
} from './OfflineRouteSvg';

export type { RouteMapDay, RouteMapStop };

const LiveStreetMap = lazy(() => import('./LiveStreetMap'));

interface DayRouteMapProps {
  days: RouteMapDay[];
  selectedDayIndex: number;
  onSelectDay?: (dayIndex: number) => void;
  highlightedStopKey?: string | null;
  compact?: boolean;
}

function detectWebGLSupport(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  try {
    const canvas = document.createElement('canvas');
    const gl =
      canvas.getContext('webgl2') ||
      canvas.getContext('webgl') ||
      canvas.getContext('experimental-webgl');
    return Boolean(gl);
  } catch {
    return false;
  }
}

function formatTime(raw: string | null): string {
  return raw ? raw.slice(0, 5) : '';
}

function formatCategory(raw: string): string {
  return raw ? raw.replace(/_/g, ' ') : '';
}

function formatLeg(sec: number | null, mode: string | null): string {
  if (!sec || sec <= 0) return 'First stop';
  const mins = Math.max(1, Math.round(sec / 60));
  const label = (mode || '').toLowerCase() === 'walking' ? 'walk' : mode || 'transit';
  return `${mins} min ${label}`;
}

function buildGoogleMapsDayUrl(stops: RouteMapStop[]): string | null {
  if (stops.length === 0) return null;
  const coords = stops.map(
    (s) => `${s.lat_snapshot.toFixed(6)},${s.lon_snapshot.toFixed(6)}`
  );
  if (coords.length === 1) {
    return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
      coords[0]
    )}`;
  }
  const origin = coords[0];
  const destination = coords[coords.length - 1];
  const waypoints = coords.slice(1, -1).join('|');
  const params = new URLSearchParams({
    api: '1',
    origin,
    destination,
  });
  if (waypoints) params.set('waypoints', waypoints);
  return `https://www.google.com/maps/dir/?${params.toString()}`;
}

interface MapBoundaryProps {
  onError: () => void;
  children: React.ReactNode;
}

interface MapBoundaryState {
  hasError: boolean;
}

class MapLoadErrorBoundary extends React.Component<
  MapBoundaryProps,
  MapBoundaryState
> {
  state: MapBoundaryState = { hasError: false };

  static getDerivedStateFromError(): MapBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error): void {
    console.warn('[Dayfold Map]', error);
    this.props.onError();
  }

  render() {
    if (this.state.hasError) {
      return null;
    }
    return this.props.children;
  }
}

const MapSkeleton: React.FC<{ compact: boolean }> = ({ compact }) => (
  <div
    className={`w-full ${
      compact ? 'h-[340px] sm:h-[380px]' : 'h-[420px] sm:h-[500px]'
    } bg-paper dark:bg-[#0F161D] flex flex-col items-center justify-center gap-2.5 animate-pulse`}
    role="status"
    aria-label="Loading street map"
  >
    <div className="w-10 h-10 rounded-full bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border flex items-center justify-center shadow-sm">
      <MapPin className="w-5 h-5 text-tealfold dark:text-tealfold-bright" />
    </div>
    <span className="text-xs font-medium text-muted dark:text-night-muted">
      Loading interactive street map…
    </span>
  </div>
);

export const DayRouteMap: React.FC<DayRouteMapProps> = ({
  days,
  selectedDayIndex,
  onSelectDay,
  highlightedStopKey,
  compact = false,
}) => {
  const { resolvedTheme } = useTheme();

  const [showAllDays, setShowAllDays] = useState(false);
  const [activeStopKey, setActiveStopKey] = useState<string | null>(null);
  const [dismissedHighlightKey, setDismissedHighlightKey] = useState<string | null>(null);
  const [tappedStopSignal, setTappedStopSignal] = useState<{
    key: string;
    seq: number;
  } | null>(null);

  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const webglSupported = useMemo(() => detectWebGLSupport(), []);
  const [styleFailed, setStyleFailed] = useState(false);
  const [liveRetryKey, setLiveRetryKey] = useState(0);

  // Track browser online / offline transitions
  useEffect(() => {
    const handleOnline = () => {
      setIsOnline(true);
      setStyleFailed(false);
      setLiveRetryKey((k) => k + 1);
    };
    const handleOffline = () => {
      setIsOnline(false);
    };
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  // Reset stop selection when switching single-day view
  useEffect(() => {
    if (!showAllDays) {
      setActiveStopKey(null);
      setTappedStopSignal(null);
    }
  }, [selectedDayIndex, showAllDays]);

  const visibleDays = useMemo(() => {
    if (showAllDays) return days;
    const match = days.find((d) => d.day_index === selectedDayIndex);
    return match ? [match] : days.slice(0, 1);
  }, [days, selectedDayIndex, showAllDays]);

  const activeDayObj = useMemo(
    () => days.find((d) => d.day_index === selectedDayIndex) ?? days[0],
    [days, selectedDayIndex]
  );

  const visibleEntries: RouteStopEntry[] = useMemo(() => {
    const list: RouteStopEntry[] = [];
    visibleDays.forEach((d) => {
      const color = DAY_COLORS[d.day_index % DAY_COLORS.length];
      const nonSkipped = d.items.filter(
        (i) =>
          i.status !== 'skipped' &&
          Number.isFinite(i.lat_snapshot) &&
          Number.isFinite(i.lon_snapshot)
      );
      nonSkipped.forEach((stop, idx) => {
        list.push({
          key: `${d.day_index}-${stop.id ?? stop.position}`,
          dayIndex: d.day_index,
          stopIndex: idx,
          stop,
          color,
        });
      });
    });
    return list;
  }, [visibleDays]);

  const effectiveHighlight =
    highlightedStopKey && highlightedStopKey !== dismissedHighlightKey
      ? highlightedStopKey
      : null;
  const effectiveActiveKey = activeStopKey ?? effectiveHighlight ?? null;

  const selectedEntry = useMemo(
    () => visibleEntries.find((e) => e.key === effectiveActiveKey) ?? null,
    [visibleEntries, effectiveActiveKey]
  );

  const activeDayStops = useMemo(
    () =>
      (activeDayObj?.items ?? []).filter(
        (i) =>
          i.status !== 'skipped' &&
          Number.isFinite(i.lat_snapshot) &&
          Number.isFinite(i.lon_snapshot)
      ),
    [activeDayObj]
  );

  const fullDayMapsUrl = useMemo(
    () => buildGoogleMapsDayUrl(activeDayStops),
    [activeDayStops]
  );

  const fallbackReason: FallbackReason | null = !isOnline
    ? 'offline'
    : !webglSupported
      ? 'no-webgl'
      : styleFailed
        ? 'style-error'
        : null;

  const useLiveMap = fallbackReason === null;

  const handleSelectStop = useCallback(
    (stopKey: string | null, dayIndex?: number) => {
      if (stopKey === null) {
        setActiveStopKey(null);
        if (highlightedStopKey) {
          setDismissedHighlightKey(highlightedStopKey);
        }
        return;
      }

      setDismissedHighlightKey(null);
      setActiveStopKey(stopKey);
      setTappedStopSignal((prev) => ({
        key: stopKey,
        seq: (prev?.seq ?? 0) + 1,
      }));

      if (showAllDays && onSelectDay && dayIndex !== undefined) {
        onSelectDay(dayIndex);
      }
    },
    [highlightedStopKey, onSelectDay, showAllDays]
  );

  const handleStyleError = useCallback(() => {
    setStyleFailed(true);
  }, []);

  const handleRetryLive = useCallback(() => {
    if (!webglSupported) return;
    if (typeof navigator !== 'undefined' && !navigator.onLine) return;
    setIsOnline(true);
    setStyleFailed(false);
    setLiveRetryKey((k) => k + 1);
  }, [webglSupported]);

  return (
    <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card overflow-hidden">
      {/* Header Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-stoneLine dark:border-night-border">
        <div className="flex items-center gap-2 min-w-0">
          <MapPin className="w-4 h-4 text-tealfold dark:text-tealfold-bright shrink-0" />
          <span className="text-sm font-semibold text-ink dark:text-night-ink truncate">
            {showAllDays
              ? `All ${days.length} days`
              : `Day ${(activeDayObj?.day_index ?? 0) + 1}${
                  activeDayObj?.area_label ? ` · ${activeDayObj.area_label}` : ''
                }`}
          </span>
        </div>

        <div className="inline-flex rounded-xl bg-paper dark:bg-night p-0.5 border border-stoneLine dark:border-night-border">
          <button
            type="button"
            onClick={() => {
              setShowAllDays(false);
              setActiveStopKey(null);
              setTappedStopSignal(null);
            }}
            className={`px-3 py-1.5 text-xs font-semibold rounded-lg transition ${
              !showAllDays
                ? 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink shadow-sm'
                : 'text-muted dark:text-night-muted'
            }`}
          >
            Day {(activeDayObj?.day_index ?? 0) + 1}
          </button>
          <button
            type="button"
            onClick={() => {
              setShowAllDays(true);
              setActiveStopKey(null);
              setTappedStopSignal(null);
            }}
            className={`px-3 py-1.5 text-xs font-semibold rounded-lg transition ${
              showAllDays
                ? 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink shadow-sm'
                : 'text-muted dark:text-night-muted'
            }`}
          >
            All days
          </button>
        </div>
      </div>

      {/* Map Viewport (Live MapLibre Street Map or Automatic Offline SVG Fallback) */}
      <div className="relative">
        {useLiveMap ? (
          <MapLoadErrorBoundary key={liveRetryKey} onError={handleStyleError}>
            <Suspense fallback={<MapSkeleton compact={compact} />}>
              <LiveStreetMap
                visibleDays={visibleDays}
                showAllDays={showAllDays}
                effectiveActiveKey={effectiveActiveKey}
                tappedStopSignal={tappedStopSignal}
                resolvedTheme={resolvedTheme}
                compact={compact}
                hasSelectedCard={Boolean(selectedEntry)}
                onSelectStop={handleSelectStop}
                onStyleError={handleStyleError}
              />
            </Suspense>
          </MapLoadErrorBoundary>
        ) : (
          <OfflineRouteSvg
            visibleDays={visibleDays}
            showAllDays={showAllDays}
            effectiveActiveKey={effectiveActiveKey}
            onSelectStop={handleSelectStop}
            compact={compact}
            fallbackReason={fallbackReason}
            canRetryLive={isOnline && webglSupported}
            onRetryLive={handleRetryLive}
          />
        )}

        {/* Floating Bottom Selected-Stop Card */}
        {selectedEntry && (
          <div
            className={`absolute inset-x-3 ${
              useLiveMap ? 'bottom-8' : 'bottom-3'
            } z-20 rounded-xl bg-surface/95 dark:bg-night-surface/95 backdrop-blur-md border border-stoneLine dark:border-night-border shadow-lg p-3`}
          >
            <div className="flex items-start justify-between gap-2.5">
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-center gap-2">
                  <span
                    className="inline-flex items-center justify-center w-5 h-5 rounded-full text-white text-[11px] font-bold shrink-0"
                    style={{ backgroundColor: selectedEntry.color }}
                  >
                    {selectedEntry.stopIndex + 1}
                  </span>
                  <p className="text-sm font-bold text-ink dark:text-night-ink truncate">
                    {selectedEntry.stop.poi_name_snapshot}
                  </p>
                  {selectedEntry.stop.is_locked && (
                    <Lock
                      className="w-3.5 h-3.5 text-terracotta dark:text-terracotta-bright shrink-0"
                      aria-label="Locked stop"
                    />
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-muted dark:text-night-muted">
                  {selectedEntry.stop.start_time_local && (
                    <span className="font-semibold text-ink dark:text-night-ink">
                      {formatTime(selectedEntry.stop.start_time_local)}
                      {selectedEntry.stop.end_time_local
                        ? `–${formatTime(selectedEntry.stop.end_time_local)}`
                        : ''}
                    </span>
                  )}
                  {selectedEntry.stop.category_snapshot && (
                    <span className="px-1.5 py-0.5 rounded bg-paper dark:bg-night border border-stoneLine/80 dark:border-night-border/80 capitalize">
                      {formatCategory(selectedEntry.stop.category_snapshot)}
                    </span>
                  )}
                  <span className="px-1.5 py-0.5 rounded bg-paper dark:bg-night border border-stoneLine/80 dark:border-night-border capitalize">
                    {selectedEntry.stop.indoor_outdoor_snap}
                  </span>
                  <span>
                    {formatLeg(
                      selectedEntry.stop.travel_from_prev_sec,
                      selectedEntry.stop.travel_mode_from_prev
                    )}
                  </span>
                </div>
              </div>

              <button
                type="button"
                onClick={() => handleSelectStop(null)}
                aria-label="Dismiss stop preview"
                className="p-1 rounded-lg text-muted hover:text-ink dark:hover:text-night-ink hover:bg-paper dark:hover:bg-night transition shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="mt-2.5 pt-2 border-t border-stoneLine/70 dark:border-night-border/70 flex items-center justify-between gap-2">
              {showAllDays ? (
                <span className="text-[11px] font-medium text-muted dark:text-night-muted">
                  Day {selectedEntry.dayIndex + 1}
                </span>
              ) : (
                <span className="text-[11px] text-muted dark:text-night-muted">
                  Stop {selectedEntry.stopIndex + 1}
                </span>
              )}
              <a
                href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
                  `${selectedEntry.stop.lat_snapshot},${selectedEntry.stop.lon_snapshot}`
                )}`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline"
              >
                Open in Google Maps
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            </div>
          </div>
        )}
      </div>

      {/* Legend & Full Day Google Maps Directions Bar */}
      <div className="px-4 py-2.5 border-t border-stoneLine dark:border-night-border bg-surface/90 dark:bg-night-surface/90 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3 text-[11px] text-muted dark:text-night-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-5 h-0.5 bg-tealfold dark:bg-tealfold-bright inline-block rounded" />
            Walk
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-5 h-0 border-t-2 border-dashed border-tealfold dark:border-tealfold-bright inline-block" />
            Transit / Drive
          </span>
        </div>

        {fullDayMapsUrl ? (
          <a
            href={fullDayMapsUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline min-h-[32px]"
          >
            <Navigation className="w-3.5 h-3.5" />
            Open full day in Google Maps
          </a>
        ) : (
          <span className="text-[11px] text-muted dark:text-night-muted">
            Tap a pin to inspect
          </span>
        )}
      </div>
    </div>
  );
};
