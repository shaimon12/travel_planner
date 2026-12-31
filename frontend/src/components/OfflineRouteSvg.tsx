import React, { useMemo } from 'react';
import { MapPin, RefreshCw, WifiOff } from 'lucide-react';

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

export interface RouteStopEntry {
  key: string;
  dayIndex: number;
  stopIndex: number;
  stop: RouteMapStop;
  color: string;
}

export const DAY_COLORS = [
  '#0F766E', // deep teal
  '#C2410C', // terracotta
  '#2563EB', // slate blue
  '#7C3AED', // plum
  '#047857', // emerald
  '#B45309', // amber
  '#BE185D', // rose
];

export type FallbackReason = 'offline' | 'no-webgl' | 'style-error';

export interface OfflineRouteSvgProps {
  visibleDays: RouteMapDay[];
  showAllDays: boolean;
  effectiveActiveKey: string | null;
  onSelectStop: (stopKey: string | null, dayIndex?: number) => void;
  compact?: boolean;
  fallbackReason?: FallbackReason;
  canRetryLive?: boolean;
  onRetryLive?: () => void;
}

export const OfflineRouteSvg: React.FC<OfflineRouteSvgProps> = ({
  visibleDays,
  showAllDays,
  effectiveActiveKey,
  onSelectStop,
  compact = false,
  fallbackReason = 'offline',
  canRetryLive = false,
  onRetryLive,
}) => {
  // Project coordinates with aspect-corrected equirectangular projection
  const projected = useMemo(() => {
    const W = 560;
    const H = compact ? 360 : 440;
    const PAD = 48;

    const allStops: Array<{
      key: string;
      dayIndex: number;
      stopIndex: number;
      stop: RouteMapStop;
    }> = [];

    visibleDays.forEach((d) => {
      const nonSkipped = d.items.filter(
        (i) =>
          i.status !== 'skipped' &&
          Number.isFinite(i.lat_snapshot) &&
          Number.isFinite(i.lon_snapshot)
      );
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
      return {
        W,
        H,
        points: [] as Array<{
          x: number;
          y: number;
          key: string;
          stopIndex: number;
          stop: RouteMapStop;
          dayIndex: number;
        }>,
        byDay: new Map<
          number,
          Array<{
            x: number;
            y: number;
            key: string;
            stopIndex: number;
            stop: RouteMapStop;
            dayIndex: number;
          }>
        >(),
      };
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

  const heightClass = compact ? 'h-[340px] sm:h-[380px]' : 'h-[420px] sm:h-[500px]';

  return (
    <div
      className={`relative w-full ${heightClass} bg-paper dark:bg-[#0F161D] select-none overflow-hidden`}
    >
      {/* Offline / Fallback Status Pill + Manual Retry */}
      <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-1.5">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-surface/95 dark:bg-night-surface/95 backdrop-blur-sm border border-stoneLine dark:border-night-border px-2.5 py-1 text-[11px] font-semibold text-muted dark:text-night-muted shadow-sm">
          {fallbackReason === 'offline' ? (
            <WifiOff className="w-3 h-3 text-terracotta dark:text-terracotta-bright" />
          ) : (
            <MapPin className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
          )}
          Offline map preview
        </span>

        {canRetryLive && onRetryLive && (
          <button
            type="button"
            onClick={onRetryLive}
            className="inline-flex items-center gap-1 rounded-full bg-surface/95 dark:bg-night-surface/95 hover:border-tealfold backdrop-blur-sm border border-stoneLine dark:border-night-border px-2.5 py-1 text-[11px] font-semibold text-tealfold dark:text-tealfold-bright shadow-sm transition"
          >
            <RefreshCw className="w-3 h-3" />
            Retry live map
          </button>
        )}
      </div>

      {projected.points.length === 0 ? (
        <div className="h-full flex flex-col items-center justify-center text-sm text-muted dark:text-night-muted px-6 text-center">
          <MapPin className="w-6 h-6 mb-2 opacity-60" />
          No active stops plotted for this day yet.
        </div>
      ) : (
        <svg
          viewBox={`0 0 ${projected.W} ${projected.H}`}
          preserveAspectRatio="xMidYMid meet"
          className="w-full h-full block"
          role="img"
          aria-label="Offline folded route map showing ordered trip stops"
          onClick={() => onSelectStop(null)}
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
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectStop(pt.key, pt.dayIndex);
                }}
                className="cursor-pointer"
                role="button"
                tabIndex={0}
                aria-label={`Stop ${pt.stopIndex + 1}: ${pt.stop.poi_name_snapshot}`}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    e.stopPropagation();
                    onSelectStop(pt.key, pt.dayIndex);
                  }
                }}
              >
                {isSelected && <circle r={21} fill={color} fillOpacity={0.22} />}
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
    </div>
  );
};
