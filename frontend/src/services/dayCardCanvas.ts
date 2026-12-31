import type { TripDayResponse, TripDetailResponse } from '../types';

export type DayCardTheme = 'paper' | 'night';

const CARD_WIDTH = 1080;
const CARD_HEIGHT = 1350;

function formatTimeShort(raw: string | null | undefined): string {
  if (!raw) return '';
  return raw.slice(0, 5);
}

function formatReadableDate(iso: string): string {
  const parts = iso.split('-').map(Number);
  if (parts.length !== 3) return iso;
  const d = new Date(parts[0], parts[1] - 1, parts[2]);
  return d.toLocaleDateString('en-US', {
    weekday: 'long',
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function truncateText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let trimmed = text;
  while (trimmed.length > 3 && ctx.measureText(`${trimmed}…`).width > maxWidth) {
    trimmed = trimmed.slice(0, -1);
  }
  return `${trimmed}…`;
}

export function renderDayCardCanvas(
  trip: TripDetailResponse,
  day: TripDayResponse,
  theme: DayCardTheme = 'paper'
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = CARD_WIDTH;
  canvas.height = CARD_HEIGHT;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  const isDark = theme === 'night';
  const palette = isDark
    ? {
        bg: '#0C1116',
        card: '#141B22',
        border: '#24303B',
        ink: '#F4F4F5',
        muted: '#94A3B8',
        primary: '#2DD4BF',
        primaryBg: 'rgba(45, 212, 191, 0.14)',
        accent: '#FB923C',
        accentBg: 'rgba(251, 146, 60, 0.15)',
        line: '#263442',
      }
    : {
        bg: '#F8F7F4',
        card: '#FFFFFF',
        border: '#E7E5E0',
        ink: '#18181B',
        muted: '#64748B',
        primary: '#0F766E',
        primaryBg: '#CCFBF1',
        accent: '#C2410C',
        accentBg: '#FFEDD5',
        line: '#E2E0DA',
      };

  // Canvas backdrop
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);

  // Subtle top fold band
  ctx.fillStyle = isDark ? '#0F2529' : '#0F766E';
  ctx.fillRect(0, 0, CARD_WIDTH, 18);

  const pad = 72;

  // Brand wordmark + day pill
  ctx.fillStyle = palette.primary;
  ctx.font = '700 28px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText('DAYFOLD', pad, 96);

  const dayPillText = `DAY ${day.day_index + 1} OF ${trip.days.length}`;
  ctx.font = '600 22px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const pillW = ctx.measureText(dayPillText).width + 36;
  roundRect(ctx, CARD_WIDTH - pad - pillW, 66, pillW, 42, 21);
  ctx.fillStyle = palette.primaryBg;
  ctx.fill();
  ctx.fillStyle = palette.primary;
  ctx.fillText(dayPillText, CARD_WIDTH - pad - pillW + 18, 95);

  // Destination title
  const cityLabel = trip.destination_name || trip.title;
  ctx.fillStyle = palette.ink;
  ctx.font = '800 62px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText(truncateText(ctx, cityLabel, CARD_WIDTH - pad * 2), pad, 182);

  // Date & Area subtitle
  const dateStr = formatReadableDate(day.trip_date);
  const areaStr = day.area_label ? `  ·  ${day.area_label}` : '';
  ctx.fillStyle = palette.muted;
  ctx.font = '500 28px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText(
    truncateText(ctx, `${dateStr}${areaStr}`, CARD_WIDTH - pad * 2),
    pad,
    230
  );

  // Weather badge + Route efficiency pill row
  let chipX = pad;
  const chipY = 264;
  const weatherText =
    day.weather_summary_json?.weather_badge ||
    day.metrics?.weather_badge ||
    'Weather checked';
  const isWeatherAlert = Boolean(
    day.weather_summary_json?.is_rain_heavy || day.weather_summary_json?.is_extreme_heat
  );

  ctx.font = '600 23px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const weatherW = Math.min(ctx.measureText(weatherText).width + 40, 480);
  roundRect(ctx, chipX, chipY, weatherW, 46, 23);
  ctx.fillStyle = isWeatherAlert ? palette.accentBg : palette.primaryBg;
  ctx.fill();
  ctx.fillStyle = isWeatherAlert ? palette.accent : palette.primary;
  ctx.fillText(truncateText(ctx, weatherText, weatherW - 36), chipX + 20, chipY + 31);
  chipX += weatherW + 16;

  if (trip.metrics?.route_efficiency_score != null) {
    const effText = `Route score ${trip.metrics.route_efficiency_score}/100`;
    const effW = ctx.measureText(effText).width + 40;
    roundRect(ctx, chipX, chipY, effW, 46, 23);
    ctx.fillStyle = palette.card;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = palette.ink;
    ctx.fillText(effText, chipX + 20, chipY + 31);
  }

  // Metric bar card
  const metricY = 342;
  const metricH = 104;
  roundRect(ctx, pad, metricY, CARD_WIDTH - pad * 2, metricH, 22);
  ctx.fillStyle = palette.card;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 2;
  ctx.stroke();

  const stopCount = day.items.filter((i) => i.status !== 'skipped').length;
  const distKm = day.metrics?.total_distance_km ?? 0;
  const travelMin = Math.round(day.metrics?.total_travel_min ?? 0);
  const indoorPct = Math.round(
    (Number(day.indoor_ratio ?? day.metrics?.indoor_ratio ?? 0.5) || 0) * 100
  );

  const stats = [
    { label: 'STOPS', value: `${stopCount}` },
    { label: 'DISTANCE', value: `${distKm.toFixed(1)} km` },
    { label: 'TRANSIT / WALK', value: `${travelMin} min` },
    { label: 'INDOOR MIX', value: `${indoorPct}%` },
  ];
  const colW = (CARD_WIDTH - pad * 2) / stats.length;
  stats.forEach((st, idx) => {
    const cx = pad + idx * colW + 26;
    if (idx > 0) {
      ctx.beginPath();
      ctx.moveTo(pad + idx * colW, metricY + 20);
      ctx.lineTo(pad + idx * colW, metricY + metricH - 20);
      ctx.strokeStyle = palette.line;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.fillStyle = palette.muted;
    ctx.font = '600 17px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillText(st.label, cx, metricY + 40);
    ctx.fillStyle = palette.ink;
    ctx.font = '700 30px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillText(st.value, cx, metricY + 80);
  });

  // Stops timeline card
  const listTop = 478;
  const listH = 716;
  roundRect(ctx, pad, listTop, CARD_WIDTH - pad * 2, listH, 26);
  ctx.fillStyle = palette.card;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 2;
  ctx.stroke();

  const visibleStops = day.items.filter((i) => i.status !== 'skipped').slice(0, 6);
  const rowStartY = listTop + 44;
  const rowHeight = visibleStops.length > 0 ? Math.min(108, Math.floor((listH - 80) / visibleStops.length)) : 100;

  if (visibleStops.length === 0) {
    ctx.fillStyle = palette.muted;
    ctx.font = '500 28px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillText('Open day — free to wander.', pad + 40, listTop + 120);
  } else {
    // Vertical spine line
    const spineX = pad + 56;
    if (visibleStops.length > 1) {
      ctx.beginPath();
      ctx.moveTo(spineX, rowStartY + 28);
      ctx.lineTo(spineX, rowStartY + (visibleStops.length - 1) * rowHeight + 28);
      ctx.strokeStyle = palette.line;
      ctx.lineWidth = 4;
      ctx.stroke();
    }

    visibleStops.forEach((stop, idx) => {
      const y = rowStartY + idx * rowHeight;

      // Numbered pin
      ctx.beginPath();
      ctx.arc(spineX, y + 26, 22, 0, Math.PI * 2);
      ctx.fillStyle = stop.is_locked ? palette.accent : palette.primary;
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.font = '700 22px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(String(idx + 1), spineX, y + 34);
      ctx.textAlign = 'left';

      // Stop name
      const textX = spineX + 44;
      const maxNameW = CARD_WIDTH - pad * 2 - 260;
      ctx.fillStyle = palette.ink;
      ctx.font = '700 29px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.fillText(truncateText(ctx, stop.poi_name_snapshot, maxNameW), textX, y + 24);

      // Category + indoor/outdoor
      const meta = `${stop.category_snapshot.replace(/_/g, ' ')}  ·  ${stop.indoor_outdoor_snap}`;
      ctx.fillStyle = palette.muted;
      ctx.font = '500 21px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.fillText(meta, textX, y + 56);

      // Time window on right
      const startT = formatTimeShort(stop.start_time_local);
      const endT = formatTimeShort(stop.end_time_local);
      if (startT) {
        const timeStr = endT ? `${startT}–${endT}` : startT;
        ctx.fillStyle = palette.muted;
        ctx.font = '600 22px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText(timeStr, CARD_WIDTH - pad - 36, y + 28);
        ctx.textAlign = 'left';
      }
    });

    const extraCount = day.items.filter((i) => i.status !== 'skipped').length - visibleStops.length;
    if (extraCount > 0) {
      ctx.fillStyle = palette.muted;
      ctx.font = '600 21px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.fillText(`+ ${extraCount} more stop${extraCount > 1 ? 's' : ''}`, pad + 100, listTop + listH - 28);
    }
  }

  // Footer: public share link (if shared) + compact data attribution
  const footerY = 1252;
  if (trip.is_public_share && trip.share_slug) {
    ctx.fillStyle = palette.primary;
    ctx.font = '700 25px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillText(`travel-planner-ai.com/s/${trip.share_slug}`, pad, footerY);
  } else {
    ctx.fillStyle = palette.ink;
    ctx.font = '600 24px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillText('Planned with Dayfold', pad, footerY);
  }

  ctx.fillStyle = palette.muted;
  ctx.font = '500 20px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText('© OpenStreetMap · Open-Meteo', pad, footerY + 38);

  return canvas;
}

export async function exportDayCardBlob(
  trip: TripDetailResponse,
  day: TripDayResponse,
  theme: DayCardTheme = 'paper'
): Promise<Blob> {
  const canvas = renderDayCardCanvas(trip, day, theme);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Could not generate Day Card PNG.'));
    }, 'image/png');
  });
}

export async function shareOrDownloadDayCard(
  trip: TripDetailResponse,
  day: TripDayResponse,
  theme: DayCardTheme = 'paper',
  preferShare = true
): Promise<'shared' | 'downloaded'> {
  const blob = await exportDayCardBlob(trip, day, theme);
  const slug = (trip.destination_slug || 'dayfold').replace(/[^a-z0-9-]/gi, '');
  const filename = `dayfold-${slug}-day-${day.day_index + 1}.png`;
  const file = new File([blob], filename, { type: 'image/png' });

  if (
    preferShare &&
    typeof navigator !== 'undefined' &&
    typeof navigator.share === 'function' &&
    typeof navigator.canShare === 'function' &&
    navigator.canShare({ files: [file] })
  ) {
    try {
      await navigator.share({
        title: `${trip.title} — Day ${day.day_index + 1}`,
        text: trip.is_public_share && trip.share_slug
          ? `Day ${day.day_index + 1} in ${trip.destination_name || trip.title} — travel-planner-ai.com/s/${trip.share_slug}`
          : `Day ${day.day_index + 1} in ${trip.destination_name || trip.title}`,
        files: [file],
      });
      return 'shared';
    } catch {
      // User cancelled or share unsupported — fall through to download
    }
  }

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  return 'downloaded';
}
