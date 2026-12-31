import React, { useMemo, useState } from 'react';
import { ExternalLink, Lock, MapPin, Navigation } from 'lucide-react';

export interface RouteMapStop {
  id?: string;
  position: number;
  poi_name_snapshot: string;
  category_snapshot: string;
  indoor_outdoor_snap: string;
  lat_snapshot: number;
  lon_snapshot: number;
  start_time_local: string | null;
  end_time_local: string | null;
  travel_from_prev_sec: number | null;
  travel_mode_from_prev: string | null;
  is_locked?: boolean;
  status: string;
}

export interface RouteMapDay {
  day_index: number;
  trip_date: string;
  area_label: string | null;
  items: RouteMapStop[];
}

interface DayRouteMapProps {
  days: RouteMapDay[];
  selectedDayIndex: number;
  onSelectDay?: (dayIndex: number) => void;
  highlightedStopKey?: string | null;
  compact?: boolean;
}

const DAY_COLORS = [
  '#0F766E', // deep teal
  '#C2410C', // terracotta
  '#2563EB', // slate blue
  '#7C3AED', // plum
  '#047857', // emerald
  '#B45309', // amber
  '#BE185D', // rose
];

function formatTime(raw: string | null): string {
  return raw ? raw.slice(0, 5) : '';
}

function formatLeg(sec: number | null, mode: string | null): string {
  if (!sec || sec <= 0) return 'First stop';
  const mins = Math.max(1, Math.round(sec / 60));
  const label = mode === 'walking' ? 'walk' : mode || 'transit';
  return `${mins} min ${label}`;
}

function buildGoogleMapsDayUrl(stops: RouteMapStop[]): string | null {
  if (stops.length === 0) return null;
  const coords = stops.map((s) => `${s.lat_snapshot.toFixed(6)},${s.lon_snapshot.toFixed(6)}`);
  if (coords.length === 1) {
    return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(coords[0])}`;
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

export const DayRouteMap: React.FC<DayRouteMapProps> = ({
  days,
  selectedDayIndex,
  onSelectDay,
  highlightedStopKey,
  compact = false,
}) => {
  const [showAllDays, setShowAllDays] = useState(false);
  const [activeStopKey, setActiveStopKey] = useState<string | null>(null);

  const visibleDays = useMemo(() => {
    if (showAllDays) return days;
    const match = days.find((d) => d.day_index === selectedDayIndex);
    return match ? [match] : days.slice(0, 1);
  }, [days, selectedDayIndex, showAllDays]);

  const activeDayObj = useMemo(
    () => days.find((d) => d.day_index === selectedDayIndex) ?? days[0],
    [days, selectedDayIndex]
  );

  // Project coordinates with aspect-corrected equirectangular projection
  const projected = useMemo(() => {
    const W = 560;
    const H = compact ? 340 : 400;
    const PAD = 44;

    const allStops: Array<{
      key: string;
      dayIndex: number;
      stopIndex: number;
      stop: RouteMapStop;
    }> = [];

    visibleDays.forEach((d) => {
      const nonSkipped = d.items.filter((i) => i.status !== 'skipped');
      nonSkipped.forEach((stop, idx) => {
        allStops.push({
          key: `${d.day_index}-${stop.id ?? stop.position}`,
          dayIndex: d.day_index,
          stopIndex: idx,
          stop,
        });
      });
    });

    if (allStops.length === 0) {
      return { W, H, points: [], byDay: new Map<number, Array<{ x: number; y: number; key: string; stopIndex: number; stop: RouteMapStop; dayIndex: number }>>() };
    }

    const lats = allStops.map((s) => s.stop.lat_snapshot);
    const midLatRad = (((Math.min(...lats) + Math.max(...lats)) / 2) * Math.PI) / 180;
    const cosLat = Math.max(0.2, Math.cos(midLatRad));

    const rawPts = allStops.map((entry) => ({
      ...entry,
      rx: entry.stop.lon_snapshot * cosLat,
      ry: entry.stop.lat_snapshot,
    }));

    const minX = Math.min(...rawPts.map((p) => p.rx));
    const maxX = Math.max(...rawPts.map((p) => p.rx));
    const minY = Math.min(...rawPts.map((p) => p.ry));
    const maxY = Math.max(...rawPts.map((p) => p.ry));

    const spanX = Math.max(maxX - minX, 0.002);
    const spanY = Math.max(maxY - minY, 0.002);

    const availW = W - PAD * 2;
    const availH = H - PAD * 2;
    const scale = Math.min(availW / spanX, availH / spanY);

    const offsetX = PAD + (availW - spanX * scale) / 2;
    const offsetY = PAD + (availH - spanY * scale) / 2;

    const points = rawPts.map((p) => ({
      key: p.key,
      dayIndex: p.dayIndex,
      stopIndex: p.stopIndex,
      stop: p.stop,
      x: offsetX + (p.rx - minX) * scale,
      y: offsetY + (maxY - p.ry) * scale,
    }));

    const byDay = new Map<number, typeof points>();
    points.forEach((pt) => {
      const list = byDay.get(pt.dayIndex) ?? [];
      list.push(pt);
      byDay.set(pt.dayIndex, list);
    });

    return { W, H, points, byDay };
  }, [visibleDays, compact]);

  const effectiveActiveKey = activeStopKey ?? highlightedStopKey ?? null;
  const selectedPoint =
    projected.points.find((p) => p.key === effectiveActiveKey) ?? null;

  const activeDayStops = useMemo(
    () => (activeDayObj?.items ?? []).filter((i) => i.status !== 'skipped'),
    [activeDayObj]
  );
  const fullDayMapsUrl = useMemo(
    () => buildGoogleMapsDayUrl(activeDayStops),
    [activeDayStops]
  );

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

      {/* Interactive SVG Map Canvas */}
      <div className="relative bg-paper dark:bg-[#0F161D] select-none">
        {projected.points.length === 0 ? (
          <div className="h-64 flex flex-col items-center justify-center text-sm text-muted dark:text-night-muted px-6 text-center">
            <MapPin className="w-6 h-6 mb-2 opacity-60" />
            No active stops plotted for this day yet.
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${projected.W} ${projected.H}`}
            className="w-full h-auto block"
            role="img"
            aria-label="Offline folded route map showing ordered trip stops"
          >
            {/* Paper fold subtle background grid */}
            <defs>
              <pattern
                id="dayfold-grid"
                width="40"
                height="40"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M 40 0 L 0 0 0 40"
                  fill="none"
                  stroke="currentColor"
                  strokeOpacity="0.06"
                  strokeWidth="1"
                />
              </pattern>
            </defs>
            <rect
              width={projected.W}
              height={projected.H}
              fill="url(#dayfold-grid)"
              className="text-ink dark:text-night-ink"
            />

            {/* Fold crease lines */}
            <line
              x1={projected.W / 3}
              y1={0}
              x2={projected.W / 3}
              y2={projected.H}
              stroke="currentColor"
              strokeOpacity="0.05"
              strokeWidth="1.5"
              className="text-ink dark:text-night-ink"
            />
            <line
              x1={(projected.W * 2) / 3}
              y1={0}
              x2={(projected.W * 2) / 3}
              y2={projected.H}
              stroke="currentColor"
              strokeOpacity="0.05"
              strokeWidth="1.5"
              className="text-ink dark:text-night-ink"
            />

            {/* Route legs per day */}
            {Array.from(projected.byDay.entries()).map(([dayIdx, pts]) => {
              const color = DAY_COLORS[dayIdx % DAY_COLORS.length];
              return (
                <g key={`legs-${dayIdx}`}>
                  {pts.map((pt, idx) => {
                    if (idx === 0) return null;
                    const prev = pts[idx - 1];
                    const mode = (pt.stop.travel_mode_from_prev || 'walking').toLowerCase();
                    const isWalk = mode === 'walking';
                    return (
                      <line
                        key={`leg-${pt.key}`}
                        x1={prev.x}
                        y1={prev.y}
                        x2={pt.x}
                        y2={pt.y}
                        stroke={color}
                        strokeWidth={showAllDays ? 2.5 : 3.2}
                        strokeOpacity={showAllDays ? 0.78 : 0.9}
                        strokeDasharray={isWalk ? undefined : '7 5'}
                        strokeLinecap="round"
                      />
                    );
                  })}
                </g>
              );
            })}

            {/* Numbered Stop Pins */}
            {projected.points.map((pt) => {
              const color = DAY_COLORS[pt.dayIndex % DAY_COLORS.length];
              const isSelected = pt.key === effectiveActiveKey;
              return (
                <g
                  key={pt.key}
                  transform={`translate(${pt.x}, ${pt.y})`}
                  onClick={() => {
                    setActiveStopKey(pt.key);
                    if (showAllDays && onSelectDay) {
                      onSelectDay(pt.dayIndex);
                    }
                  }}
                  className="cursor-pointer"
                  role="button"
                  tabIndex={0}
                  aria-label={`Stop ${pt.stopIndex + 1}: ${pt.stop.poi_name_snapshot}`}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setActiveStopKey(pt.key);
                    }
                  }}
                >
                  {isSelected && (
                    <circle
                      r={20}
                      fill={color}
                      fillOpacity={0.2}
                    />
                  )}
                  <circle
                    r={isSelected ? 15 : 13}
                    fill={color}
                    stroke="#FFFFFF"
                    strokeWidth={2.5}
                  />
                  <text
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="#FFFFFF"
                    fontSize="11"
                    fontWeight="700"
                    style={{ pointerEvents: 'none' }}
                  >
                    {pt.stopIndex + 1}
                  </text>
                  {pt.stop.is_locked && (
                    <circle
                      cx={10}
                      cy={-10}
                      r={5}
                      fill="#C2410C"
                      stroke="#FFFFFF"
                      strokeWidth={1.6}
                    />
                  )}
                </g>
              );
            })}
          </svg>
        )}

        {/* Map Legend Overlay */}
        <div className="px-4 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted dark:text-night-muted border-t border-stoneLine/70 dark:border-night-border/70 bg-surface/80 dark:bg-night-surface/80">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-5 h-0.5 bg-tealfold dark:bg-tealfold-bright inline-block rounded" />
              Walk
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-5 h-0 border-t-2 border-dashed border-tealfold dark:border-tealfold-bright inline-block" />
              Transit / Drive
            </span>
          </div>
          <span>Tap a pin to inspect</span>
        </div>
      </div>

      {/* Selected Stop Preview Pill */}
      {selectedPoint && (
        <div className="px-4 py-3 bg-tealfold/5 dark:bg-tealfold-bright/10 border-t border-stoneLine dark:border-night-border flex items-start justify-between gap-3">
          <div className="min-w-0 space-y-0.5">
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-tealfold text-white text-[11px] font-bold shrink-0">
                {selectedPoint.stopIndex + 1}
              </span>
              <p className="text-sm font-semibold text-ink dark:text-night-ink truncate">
                {selectedPoint.stop.poi_name_snapshot}
              </p>
              {selectedPoint.stop.is_locked && (
                <Lock className="w-3.5 h-3.5 text-terracotta dark:text-terracotta-bright shrink-0" />
              )}
            </div>
            <p className="text-xs text-muted dark:text-night-muted">
              {selectedPoint.stop.start_time_local
                ? `${formatTime(selectedPoint.stop.start_time_local)}${
                    selectedPoint.stop.end_time_local
                      ? `–${formatTime(selectedPoint.stop.end_time_local)}`
                      : ''
                  } · `
                : ''}
              <span className="capitalize">{selectedPoint.stop.indoor_outdoor_snap}</span>
              {' · '}
              {formatLeg(
                selectedPoint.stop.travel_from_prev_sec,
                selectedPoint.stop.travel_mode_from_prev
              )}
            </p>
          </div>
          <a
            href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
              `${selectedPoint.stop.lat_snapshot},${selectedPoint.stop.lon_snapshot}`
            )}`}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline shrink-0 py-1"
          >
            Maps
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      )}

      {/* Full Day Google Maps Deep Link */}
      {fullDayMapsUrl && (
        <div className="px-4 py-2.5 border-t border-stoneLine dark:border-night-border flex items-center justify-between gap-2">
          <span className="text-xs text-muted dark:text-night-muted">
            Offline SVG preview · works without signal
          </span>
          <a
            href={fullDayMapsUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-tealfold dark:text-tealfold-bright hover:underline min-h-[36px]"
          >
            <Navigation className="w-3.5 h-3.5" />
            Open Day {(activeDayObj?.day_index ?? 0) + 1} in Google Maps
          </a>
        </div>
      )}
    </div>
  );
};
