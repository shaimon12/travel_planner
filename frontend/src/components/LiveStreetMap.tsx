import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  LngLatBounds,
  Map as MapLibreMap,
  Marker,
  setWorkerUrl,
  type GeoJSONSource,
} from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import 'maplibre-gl/dist/maplibre-gl.css';
import { LocateFixed, MapPin, Minus, Plus } from 'lucide-react';
import {
  DAY_COLORS,
  type RouteMapDay,
  type RouteStopEntry,
} from './OfflineRouteSvg';

setWorkerUrl(workerUrl);

const STYLE_LIGHT = 'https://tiles.openfreemap.org/styles/liberty';
const STYLE_DARK = 'https://tiles.openfreemap.org/styles/dark';

const ROUTE_SOURCE_ID = 'dayfold-route-legs';
const ROUTE_CASING_LAYER_ID = 'dayfold-route-casing';
const ROUTE_WALK_LAYER_ID = 'dayfold-route-walk';
const ROUTE_TRANSIT_LAYER_ID = 'dayfold-route-transit';

const INITIAL_STYLE_TIMEOUT_MS = 10000;

export interface LiveStreetMapProps {
  visibleDays: RouteMapDay[];
  showAllDays: boolean;
  effectiveActiveKey: string | null;
  tappedStopSignal: { key: string; seq: number } | null;
  resolvedTheme: 'light' | 'dark';
  compact?: boolean;
  hasSelectedCard?: boolean;
  onSelectStop: (stopKey: string | null, dayIndex?: number) => void;
  onStyleError: () => void;
}

interface MarkerHandle {
  marker: Marker;
  root: HTMLButtonElement;
  circle: HTMLSpanElement;
  halo: HTMLSpanElement;
  color: string;
}

function buildRouteGeoJson(
  visibleDays: RouteMapDay[]
): GeoJSON.FeatureCollection<GeoJSON.LineString> {
  const features: Array<GeoJSON.Feature<GeoJSON.LineString>> = [];

  visibleDays.forEach((day) => {
    const color = DAY_COLORS[day.day_index % DAY_COLORS.length];
    const stops = day.items.filter(
      (i) =>
        i.status !== 'skipped' &&
        Number.isFinite(i.lat_snapshot) &&
        Number.isFinite(i.lon_snapshot)
    );

    for (let idx = 1; idx < stops.length; idx += 1) {
      const prev = stops[idx - 1];
      const curr = stops[idx];
      const mode = (curr.travel_mode_from_prev || 'walking').toLowerCase();
      const isWalk = mode === 'walking';

      features.push({
        type: 'Feature',
        properties: {
          color,
          isWalk,
          dayIndex: day.day_index,
        },
        geometry: {
          type: 'LineString',
          coordinates: [
            [prev.lon_snapshot, prev.lat_snapshot],
            [curr.lon_snapshot, curr.lat_snapshot],
          ],
        },
      });
    }
  });

  return {
    type: 'FeatureCollection',
    features,
  };
}

const LiveStreetMap: React.FC<LiveStreetMapProps> = ({
  visibleDays,
  showAllDays,
  effectiveActiveKey,
  tappedStopSignal,
  resolvedTheme,
  compact = false,
  hasSelectedCard = false,
  onSelectStop,
  onStyleError,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const markersRef = useRef<Map<string, MarkerHandle>>(new Map());

  const [styleReady, setStyleReady] = useState(false);

  const entries: RouteStopEntry[] = useMemo(() => {
    const list: RouteStopEntry[] = [];
    visibleDays.forEach((day) => {
      const color = DAY_COLORS[day.day_index % DAY_COLORS.length];
      const nonSkipped = day.items.filter(
        (i) =>
          i.status !== 'skipped' &&
          Number.isFinite(i.lat_snapshot) &&
          Number.isFinite(i.lon_snapshot)
      );
      nonSkipped.forEach((stop, idx) => {
        list.push({
          key: `${day.day_index}-${stop.id ?? stop.position}`,
          dayIndex: day.day_index,
          stopIndex: idx,
          stop,
          color,
        });
      });
    });
    return list;
  }, [visibleDays]);

  const routeGeoJson = useMemo(
    () => buildRouteGeoJson(visibleDays),
    [visibleDays]
  );

  // Refs for latest values inside MapLibre event listeners (avoids stale closures)
  const entriesRef = useRef(entries);
  entriesRef.current = entries;

  const routeGeoJsonRef = useRef(routeGeoJson);
  routeGeoJsonRef.current = routeGeoJson;

  const showAllDaysRef = useRef(showAllDays);
  showAllDaysRef.current = showAllDays;

  const themeRef = useRef(resolvedTheme);
  themeRef.current = resolvedTheme;

  const hasSelectedCardRef = useRef(hasSelectedCard);
  hasSelectedCardRef.current = hasSelectedCard;

  const onSelectStopRef = useRef(onSelectStop);
  onSelectStopRef.current = onSelectStop;

  const onStyleErrorRef = useRef(onStyleError);
  onStyleErrorRef.current = onStyleError;

  const styleLoadedRef = useRef(false);
  const mapLoadedRef = useRef(false);
  const switchingStyleRef = useRef(false);
  const reportedErrorRef = useRef(false);
  const loadTimerRef = useRef<number | null>(null);
  const currentStyleUrlRef = useRef<string>(
    resolvedTheme === 'dark' ? STYLE_DARK : STYLE_LIGHT
  );
  const initialFitDoneRef = useRef(false);
  const pendingFitRef = useRef(false);

  const clearLoadTimer = useCallback(() => {
    if (loadTimerRef.current !== null) {
      window.clearTimeout(loadTimerRef.current);
      loadTimerRef.current = null;
    }
  }, []);

  const reportFatalError = useCallback(
    (err?: unknown) => {
      clearLoadTimer();
      if (err !== undefined) {
        console.warn('[Dayfold Map]', err);
      }
      if (reportedErrorRef.current) return;
      reportedErrorRef.current = true;
      onStyleErrorRef.current();
    },
    [clearLoadTimer]
  );

  const syncRouteLayers = useCallback((map: MapLibreMap) => {
    if (!map || !map.isStyleLoaded()) return;

    const geojson = routeGeoJsonRef.current;
    const isDark = themeRef.current === 'dark';
    const showAll = showAllDaysRef.current;
    const casingColor = isDark
      ? 'rgba(12, 17, 22, 0.78)'
      : 'rgba(255, 255, 255, 0.9)';
    const lineWidth = showAll ? 3 : 3.8;
    const casingWidth = showAll ? 5.2 : 6.4;

    try {
      const existingSource = map.getSource(ROUTE_SOURCE_ID) as
        | GeoJSONSource
        | undefined;

      if (existingSource) {
        existingSource.setData(geojson);
        if (map.getLayer(ROUTE_CASING_LAYER_ID)) {
          map.setPaintProperty(ROUTE_CASING_LAYER_ID, 'line-color', casingColor);
          map.setPaintProperty(ROUTE_CASING_LAYER_ID, 'line-width', casingWidth);
        }
        if (map.getLayer(ROUTE_WALK_LAYER_ID)) {
          map.setPaintProperty(ROUTE_WALK_LAYER_ID, 'line-width', lineWidth);
        }
        if (map.getLayer(ROUTE_TRANSIT_LAYER_ID)) {
          map.setPaintProperty(ROUTE_TRANSIT_LAYER_ID, 'line-width', lineWidth);
        }
        return;
      }

      map.addSource(ROUTE_SOURCE_ID, {
        type: 'geojson',
        data: geojson,
      });

      map.addLayer({
        id: ROUTE_CASING_LAYER_ID,
        type: 'line',
        source: ROUTE_SOURCE_ID,
        layout: {
          'line-cap': 'round',
          'line-join': 'round',
        },
        paint: {
          'line-color': casingColor,
          'line-width': casingWidth,
          'line-opacity': 0.9,
        },
      });

      // Solid route polyline for walking legs
      map.addLayer({
        id: ROUTE_WALK_LAYER_ID,
        type: 'line',
        source: ROUTE_SOURCE_ID,
        filter: ['==', ['get', 'isWalk'], true],
        layout: {
          'line-cap': 'round',
          'line-join': 'round',
        },
        paint: {
          'line-color': ['get', 'color'],
          'line-width': lineWidth,
          'line-opacity': 0.95,
        },
      });

      // Dashed route polyline for transit / driving legs
      map.addLayer({
        id: ROUTE_TRANSIT_LAYER_ID,
        type: 'line',
        source: ROUTE_SOURCE_ID,
        filter: ['==', ['get', 'isWalk'], false],
        layout: {
          'line-cap': 'butt',
          'line-join': 'round',
        },
        paint: {
          'line-color': ['get', 'color'],
          'line-width': lineWidth,
          'line-opacity': 0.92,
          'line-dasharray': [2.2, 1.5],
        },
      });
    } catch {
      // Ignore transient style mutation races during rapid theme switch or unmount
    }
  }, []);

  const fitToStops = useCallback(
    (map: MapLibreMap, stopEntries: RouteStopEntry[], animate: boolean) => {
      if (stopEntries.length === 0) return;

      const container = containerRef.current;
      if (!container || container.clientWidth === 0 || container.clientHeight === 0) {
        pendingFitRef.current = true;
        return;
      }

      const bottomPad = hasSelectedCardRef.current ? 128 : 54;

      if (stopEntries.length === 1) {
        const only = stopEntries[0].stop;
        map.easeTo({
          center: [only.lon_snapshot, only.lat_snapshot],
          zoom: 14.5,
          padding: { top: 48, right: 56, bottom: bottomPad, left: 48 },
          duration: animate ? 520 : 0,
        });
        return;
      }

      const bounds = new LngLatBounds();
      stopEntries.forEach((entry) => {
        bounds.extend([entry.stop.lon_snapshot, entry.stop.lat_snapshot]);
      });

      map.fitBounds(bounds, {
        padding: { top: 52, right: 64, bottom: bottomPad, left: 48 },
        maxZoom: 15.5,
        duration: animate ? 580 : 0,
      });
    },
    []
  );

  // Initialize MapLibre instance once on mount
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    reportedErrorRef.current = false;
    styleLoadedRef.current = false;
    mapLoadedRef.current = false;
    switchingStyleRef.current = false;
    initialFitDoneRef.current = false;
    pendingFitRef.current = false;
    clearLoadTimer();

    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      reportFatalError('Browser is offline; falling back to offline map preview');
      return;
    }

    const initialStyle = themeRef.current === 'dark' ? STYLE_DARK : STYLE_LIGHT;
    currentStyleUrlRef.current = initialStyle;

    const initialEntries = entriesRef.current;
    const initialCenter: [number, number] =
      initialEntries.length > 0
        ? [initialEntries[0].stop.lon_snapshot, initialEntries[0].stop.lat_snapshot]
        : [0, 20];

    let map: MapLibreMap;
    try {
      map = new MapLibreMap({
        container,
        style: initialStyle,
        center: initialCenter,
        zoom: initialEntries.length === 1 ? 14.5 : 12,
        attributionControl: false,
        dragRotate: false,
        pitchWithRotate: false,
      });
    } catch (err) {
      reportFatalError(err);
      return;
    }

    mapRef.current = map;

    // Failsafe timeout if the map fails to emit 'load' (e.g. blocked network / captive portal)
    loadTimerRef.current = window.setTimeout(() => {
      loadTimerRef.current = null;
      if (!mapLoadedRef.current) {
        reportFatalError(
          `Map failed to emit 'load' within ${INITIAL_STYLE_TIMEOUT_MS}ms for style ${currentStyleUrlRef.current}`
        );
      }
    }, INITIAL_STYLE_TIMEOUT_MS);

    const handleStyleLoad = () => {
      styleLoadedRef.current = true;
      if (switchingStyleRef.current) {
        switchingStyleRef.current = false;
        clearLoadTimer();
      }
      setStyleReady(true);
      syncRouteLayers(map);
      map.resize();

      if (!initialFitDoneRef.current && entriesRef.current.length > 0) {
        if (container.clientWidth > 0 && container.clientHeight > 0) {
          fitToStops(map, entriesRef.current, false);
          initialFitDoneRef.current = true;
          pendingFitRef.current = false;
        } else {
          pendingFitRef.current = true;
        }
      }
    };

    const handleMapLoad = () => {
      mapLoadedRef.current = true;
      clearLoadTimer();
      map.resize();
      syncRouteLayers(map);
    };

    const handleMapError = (evt: {
      error?: { name?: string; message?: string; status?: number; url?: string };
      sourceId?: string;
      tile?: unknown;
    }) => {
      const err = evt?.error;
      console.warn('[Dayfold Map]', err ?? evt);

      if (typeof navigator !== 'undefined' && navigator.onLine === false) {
        reportFatalError();
        return;
      }

      const errName = typeof err?.name === 'string' ? err.name : '';
      const errMessage = typeof err?.message === 'string' ? err.message : '';
      const errUrl = typeof err?.url === 'string' ? err.url : '';

      // Ignore cancelled / aborted requests (e.g. rapid pan/zoom or style switch)
      if (errName === 'AbortError' || /\babort(ed)?\b/i.test(errMessage)) {
        return;
      }

      // Non-fatal tile / source errors should never trigger the offline fallback
      if (evt?.tile || evt?.sourceId) {
        return;
      }

      // Only trigger fallback on failures of the style JSON request itself
      const activeStyleUrl = currentStyleUrlRef.current;
      const isStyleJsonUrl =
        Boolean(
          errUrl &&
            (errUrl === activeStyleUrl || errUrl.startsWith(`${activeStyleUrl}?`))
        ) || errMessage.includes(activeStyleUrl);

      const isPreStyleNetworkFailure = !styleLoadedRef.current && !errUrl;

      if (isStyleJsonUrl || isPreStyleNetworkFailure) {
        reportFatalError();
      }
    };

    const handleCanvasClick = () => {
      onSelectStopRef.current(null);
    };

    map.on('style.load', handleStyleLoad);
    map.on('load', handleMapLoad);
    map.on('error', handleMapError);
    map.on('click', handleCanvasClick);

    // Ensure proper sizing right after first layout paint (important on mobile Map tab)
    const rafId = window.requestAnimationFrame(() => {
      if (mapRef.current && container.clientWidth > 0 && container.clientHeight > 0) {
        mapRef.current.resize();
      }
    });

    // ResizeObserver handles mobile Map tab activation, orientation change, and responsive layout shifts
    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver((obsEntries) => {
        const rect = obsEntries[0]?.contentRect;
        if (!rect || rect.width <= 0 || rect.height <= 0) return;
        const activeMap = mapRef.current;
        if (!activeMap) return;
        activeMap.resize();
        if (pendingFitRef.current && entriesRef.current.length > 0) {
          pendingFitRef.current = false;
          fitToStops(activeMap, entriesRef.current, false);
          initialFitDoneRef.current = true;
        }
      });
      resizeObserver.observe(container);
    }

    // IntersectionObserver catches containers becoming visible inside tabs or sticky panes
    let intersectionObserver: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== 'undefined') {
      intersectionObserver = new IntersectionObserver(
        (obsEntries) => {
          if (obsEntries.some((entry) => entry.isIntersecting)) {
            window.requestAnimationFrame(() => {
              const activeMap = mapRef.current;
              if (!activeMap) return;
              activeMap.resize();
              if (pendingFitRef.current && entriesRef.current.length > 0) {
                pendingFitRef.current = false;
                fitToStops(activeMap, entriesRef.current, false);
                initialFitDoneRef.current = true;
              }
            });
          }
        },
        { threshold: 0.05 }
      );
      intersectionObserver.observe(container);
    }

    return () => {
      clearLoadTimer();
      window.cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      intersectionObserver?.disconnect();

      markersRef.current.forEach((handle) => handle.marker.remove());
      markersRef.current.clear();

      map.off('style.load', handleStyleLoad);
      map.off('load', handleMapLoad);
      map.off('error', handleMapError);
      map.off('click', handleCanvasClick);
      map.remove();
      mapRef.current = null;
    };
  }, [clearLoadTimer, fitToStops, reportFatalError, syncRouteLayers]);

  // Switch OpenFreeMap Light / Dark style cleanly when theme toggles
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const nextStyleUrl = resolvedTheme === 'dark' ? STYLE_DARK : STYLE_LIGHT;
    if (currentStyleUrlRef.current === nextStyleUrl) return;

    currentStyleUrlRef.current = nextStyleUrl;
    switchingStyleRef.current = true;
    styleLoadedRef.current = false;
    setStyleReady(false);
    clearLoadTimer();

    loadTimerRef.current = window.setTimeout(() => {
      loadTimerRef.current = null;
      if (!styleLoadedRef.current) {
        reportFatalError(
          `Map style switch failed to load within ${INITIAL_STYLE_TIMEOUT_MS}ms for style ${nextStyleUrl}`
        );
      }
    }, INITIAL_STYLE_TIMEOUT_MS);

    try {
      map.setStyle(nextStyleUrl);
    } catch (err) {
      reportFatalError(err);
    }
  }, [clearLoadTimer, resolvedTheme, reportFatalError]);

  // Keep GeoJSON route polylines synchronized whenever stops/days/theme update
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !styleReady) return;
    syncRouteLayers(map);
  }, [routeGeoJson, showAllDays, resolvedTheme, styleReady, syncRouteLayers]);

  // Reconcile custom numbered HTML markers whenever visible stops change
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    // Clear previous markers cleanly
    markersRef.current.forEach((handle) => handle.marker.remove());
    markersRef.current.clear();

    entries.forEach((entry) => {
      const root = document.createElement('button');
      root.type = 'button';
      root.setAttribute(
        'aria-label',
        `Stop ${entry.stopIndex + 1}: ${entry.stop.poi_name_snapshot}${
          entry.stop.is_locked ? ' (locked)' : ''
        }`
      );
      root.style.position = 'relative';
      root.style.width = '34px';
      root.style.height = '34px';
      root.style.display = 'flex';
      root.style.alignItems = 'center';
      root.style.justifyContent = 'center';
      root.style.background = 'transparent';
      root.style.border = 'none';
      root.style.padding = '0';
      root.style.cursor = 'pointer';
      root.style.outline = 'none';

      // Soft outer halo shown on active stop
      const halo = document.createElement('span');
      halo.style.position = 'absolute';
      halo.style.inset = '-4px';
      halo.style.borderRadius = '9999px';
      halo.style.backgroundColor = entry.color;
      halo.style.opacity = '0';
      halo.style.transform = 'scale(0.8)';
      halo.style.transition = 'opacity 180ms ease, transform 180ms ease';
      halo.style.pointerEvents = 'none';

      // Numbered circle badge (never scale the root marker element directly)
      const circle = document.createElement('span');
      circle.textContent = String(entry.stopIndex + 1);
      circle.style.position = 'relative';
      circle.style.width = '28px';
      circle.style.height = '28px';
      circle.style.borderRadius = '9999px';
      circle.style.backgroundColor = entry.color;
      circle.style.color = '#FFFFFF';
      circle.style.fontSize = '12px';
      circle.style.fontWeight = '700';
      circle.style.lineHeight = '1';
      circle.style.display = 'flex';
      circle.style.alignItems = 'center';
      circle.style.justifyContent = 'center';
      circle.style.border = '2.5px solid #FFFFFF';
      circle.style.boxShadow = entry.stop.is_locked
        ? '0 0 0 2px rgba(194, 65, 12, 0.72), 0 3px 8px rgba(15, 23, 42, 0.34)'
        : '0 3px 8px rgba(15, 23, 42, 0.32)';
      circle.style.transition = 'transform 160ms ease, box-shadow 160ms ease';
      circle.style.userSelect = 'none';

      // Subtle terracotta lock dot on locked stops
      if (entry.stop.is_locked) {
        const lockDot = document.createElement('span');
        lockDot.title = 'Locked stop';
        lockDot.style.position = 'absolute';
        lockDot.style.top = '-3px';
        lockDot.style.right = '-3px';
        lockDot.style.width = '10px';
        lockDot.style.height = '10px';
        lockDot.style.borderRadius = '9999px';
        lockDot.style.backgroundColor = '#C2410C';
        lockDot.style.border = '2px solid #FFFFFF';
        lockDot.style.pointerEvents = 'none';
        circle.appendChild(lockDot);
      }

      root.appendChild(halo);
      root.appendChild(circle);

      const triggerSelect = (e: Event) => {
        e.stopPropagation();
        onSelectStopRef.current(entry.key, entry.dayIndex);
      };

      root.addEventListener('click', triggerSelect);
      root.addEventListener('keydown', (e: KeyboardEvent) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          triggerSelect(e);
        }
      });

      const marker = new Marker({
        element: root,
        anchor: 'center',
      })
        .setLngLat([entry.stop.lon_snapshot, entry.stop.lat_snapshot])
        .addTo(map);

      markersRef.current.set(entry.key, {
        marker,
        root,
        circle,
        halo,
        color: entry.color,
      });
    });
  }, [entries]);

  // Highlight active stop marker with scale + halo + top z-index without recreating markers
  useEffect(() => {
    markersRef.current.forEach((handle, key) => {
      const isSelected = key === effectiveActiveKey;
      handle.root.style.zIndex = isSelected ? '10' : '1';
      handle.circle.style.transform = isSelected ? 'scale(1.2)' : 'scale(1)';
      handle.halo.style.opacity = isSelected ? '0.26' : '0';
      handle.halo.style.transform = isSelected ? 'scale(1.18)' : 'scale(0.8)';
    });
  }, [effectiveActiveKey, entries]);

  // Auto-fit map bounds whenever selected day or "All days" toggle changes
  const viewSignature = useMemo(() => {
    const dayIds = visibleDays.map((d) => d.day_index).join(',');
    const coordIds = entries
      .map(
        (e) =>
          `${e.key}@${e.stop.lat_snapshot.toFixed(4)},${e.stop.lon_snapshot.toFixed(4)}`
      )
      .join('|');
    return `${showAllDays ? 'all' : 'single'}:${dayIds}:${coordIds}`;
  }, [visibleDays, entries, showAllDays]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || entries.length === 0) return;

    const shouldAnimate = initialFitDoneRef.current;
    fitToStops(map, entries, shouldAnimate);
    if (
      containerRef.current &&
      containerRef.current.clientWidth > 0 &&
      containerRef.current.clientHeight > 0
    ) {
      initialFitDoneRef.current = true;
    }
  }, [viewSignature, entries, fitToStops]);

  // Gently fly / pan to a stop when tapped
  useEffect(() => {
    if (!tappedStopSignal) return;
    const map = mapRef.current;
    if (!map) return;

    const target = entriesRef.current.find((e) => e.key === tappedStopSignal.key);
    if (!target) return;

    map.easeTo({
      center: [target.stop.lon_snapshot, target.stop.lat_snapshot],
      zoom: Math.max(map.getZoom(), 14.2),
      padding: {
        top: 40,
        right: 48,
        bottom: hasSelectedCardRef.current ? 132 : 48,
        left: 40,
      },
      duration: 480,
    });
  }, [tappedStopSignal]);

  const handleZoomIn = () => {
    mapRef.current?.zoomIn({ duration: 240 });
  };

  const handleZoomOut = () => {
    mapRef.current?.zoomOut({ duration: 240 });
  };

  const handleRecenter = () => {
    const map = mapRef.current;
    if (!map || entriesRef.current.length === 0) return;
    fitToStops(map, entriesRef.current, true);
  };

  const heightClass = compact ? 'h-[340px] sm:h-[380px]' : 'h-[420px] sm:h-[500px]';

  return (
    <div
      className={`relative w-full ${heightClass} bg-paper dark:bg-[#0F161D] overflow-hidden`}
    >
      {/* MapLibre WebGL Container */}
      <div
        ref={containerRef}
        className="w-full h-full"
        role="region"
        aria-label="Interactive street map showing ordered trip stops"
      />

      {/* Empty State Overlay */}
      {entries.length === 0 && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-paper/90 dark:bg-[#0F161D]/90 text-sm text-muted dark:text-night-muted px-6 text-center">
          <MapPin className="w-6 h-6 mb-2 opacity-60" />
          No active stops plotted for this day yet.
        </div>
      )}

      {/* Subtle loading overlay before initial vector style finishes */}
      {!styleReady && entries.length > 0 && (
        <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-paper/65 dark:bg-[#0F161D]/65 backdrop-blur-[1px] transition-opacity">
          <span className="rounded-full bg-surface/95 dark:bg-night-surface/95 border border-stoneLine dark:border-night-border px-3 py-1 text-xs font-medium text-muted dark:text-night-muted shadow-sm">
            Loading street map…
          </span>
        </div>
      )}

      {/* Zoom Controls & Recenter Button */}
      {entries.length > 0 && (
        <div className="absolute top-3 right-3 z-10 flex flex-col items-end gap-1.5">
          <div className="flex flex-col rounded-xl bg-surface/95 dark:bg-night-surface/95 backdrop-blur-sm border border-stoneLine dark:border-night-border shadow-sm overflow-hidden">
            <button
              type="button"
              onClick={handleZoomIn}
              aria-label="Zoom in"
              title="Zoom in"
              className="w-9 h-9 flex items-center justify-center text-ink dark:text-night-ink hover:bg-paper dark:hover:bg-night transition border-b border-stoneLine/80 dark:border-night-border/80"
            >
              <Plus className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={handleZoomOut}
              aria-label="Zoom out"
              title="Zoom out"
              className="w-9 h-9 flex items-center justify-center text-ink dark:text-night-ink hover:bg-paper dark:hover:bg-night transition"
            >
              <Minus className="w-4 h-4" />
            </button>
          </div>

          <button
            type="button"
            onClick={handleRecenter}
            aria-label="Recenter map on stops"
            title="Recenter map"
            className="inline-flex items-center gap-1.5 rounded-xl bg-surface/95 dark:bg-night-surface/95 hover:border-tealfold backdrop-blur-sm border border-stoneLine dark:border-night-border px-2.5 py-2 text-[11px] font-semibold text-ink dark:text-night-ink shadow-sm transition"
          >
            <LocateFixed className="w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright" />
            <span>Recenter</span>
          </button>
        </div>
      )}

      {/* Compact Native Attribution in Map Corner */}
      <div
        className="absolute bottom-1.5 right-2 z-10 rounded-md bg-surface/85 dark:bg-night-surface/85 backdrop-blur-xs border border-stoneLine/70 dark:border-night-border/70 px-2 py-0.5 text-[10px] leading-tight text-muted dark:text-night-muted"
        aria-label="Map attribution"
      >
        <a
          href="https://openfreemap.org"
          target="_blank"
          rel="noopener noreferrer"
          className="hover:underline"
        >
          OpenFreeMap
        </a>
        {' · '}
        <a
          href="https://www.openmaptiles.org/"
          target="_blank"
          rel="noopener noreferrer"
          className="hover:underline"
        >
          © OpenMapTiles
        </a>
        {' · '}
        <a
          href="https://www.openstreetmap.org/copyright"
          target="_blank"
          rel="noopener noreferrer"
          className="hover:underline"
        >
          © OpenStreetMap
        </a>
      </div>
    </div>
  );
};

export default LiveStreetMap;
