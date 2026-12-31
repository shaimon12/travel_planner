import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Briefcase,
  Calendar,
  Compass,
  Gauge,
  Globe,
  HardDrive,
  MapPin,
  Trash2,
} from 'lucide-react';
import { deleteTrip, extractErrorMessage, getTrip, listTrips } from '../services/api';
import { offlineStore, type StoredTripRecord } from '../services/offlineStore';
import { useAuth } from '../context/AuthContext';
import type { TripDetailResponse, TripResponse } from '../types';

interface MergedTripCard {
  id: string;
  title: string;
  destinationLabel: string;
  start_date: string;
  end_date: string;
  pace: string;
  is_public_share: boolean;
  share_slug: string | null;
  stopCount: number | null;
  routeScore: number | null;
  savedOffline: boolean;
  isGuest: boolean;
  updated_at: string;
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

export const TripsPage: React.FC = () => {
  const navigate = useNavigate();
  const { user, guestTripIds, removeGuestTripId } = useAuth();

  const [filter, setFilter] = useState<'upcoming' | 'past'>('upcoming');
  const [trips, setTrips] = useState<MergedTripCard[]>([]);
  const [loading, setLoading] = useState(true);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadTrips = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const localRecords: StoredTripRecord[] = await offlineStore.getAllTrips();
      const localById = new Map<string, TripDetailResponse>();
      localRecords.forEach((rec) => localById.set(rec.id, rec.trip));

      const merged = new Map<string, MergedTripCard>();

      const addFromDetail = (detail: TripDetailResponse, savedOffline: boolean) => {
        const stopCount =
          detail.metrics?.total_stops ??
          detail.days.reduce((sum, d) => sum + d.items.length, 0);
        merged.set(detail.id, {
          id: detail.id,
          title: detail.title,
          destinationLabel: detail.destination_name || detail.title,
          start_date: detail.start_date,
          end_date: detail.end_date,
          pace: detail.pace,
          is_public_share: detail.is_public_share,
          share_slug: detail.share_slug,
          stopCount,
          routeScore: detail.metrics?.route_efficiency_score ?? null,
          savedOffline,
          isGuest: detail.is_guest,
          updated_at: detail.updated_at,
        });
      };

      const addFromSummary = (summary: TripResponse, cached?: TripDetailResponse) => {
        if (cached) {
          addFromDetail(
            {
              ...cached,
              title: summary.title,
              is_public_share: summary.is_public_share,
              share_slug: summary.share_slug,
              updated_at: summary.updated_at,
            },
            true
          );
          return;
        }
        merged.set(summary.id, {
          id: summary.id,
          title: summary.title,
          destinationLabel: summary.title,
          start_date: summary.start_date,
          end_date: summary.end_date,
          pace: summary.pace,
          is_public_share: summary.is_public_share,
          share_slug: summary.share_slug,
          stopCount: null,
          routeScore: null,
          savedOffline: false,
          isGuest: summary.is_guest,
          updated_at: summary.updated_at,
        });
      };

      if (user) {
        try {
          const serverList = await listTrips();
          serverList.forEach((t) => addFromSummary(t, localById.get(t.id)));
        } catch {
          // Offline — fall back to cached user trips
          localRecords
            .filter((r) => r.trip.user_id === user.id)
            .forEach((r) => addFromDetail(r.trip, true));
        }
      }

      // Include local guest trips (for guests or offline access)
      for (const rec of localRecords) {
        if (!merged.has(rec.id)) {
          if (!user || rec.trip.user_id === user.id || rec.trip.is_guest) {
            addFromDetail(rec.trip, true);
          }
        }
      }

      // If guest has tracked IDs not yet in IndexedDB, try hydrating them
      if (!user && guestTripIds.length > 0 && navigator.onLine) {
        for (const gid of guestTripIds) {
          if (!merged.has(gid)) {
            try {
              const fetched = await getTrip(gid);
              addFromDetail(fetched, true);
            } catch {
              // Ignore deleted/inaccessible guest IDs
            }
          }
        }
      }

      const sorted = Array.from(merged.values()).sort((a, b) =>
        a.start_date.localeCompare(b.start_date)
      );
      setTrips(sorted);
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not load your trips.'));
    } finally {
      setLoading(false);
    }
  }, [user, guestTripIds]);

  useEffect(() => {
    void loadTrips();
  }, [loadTrips]);

  const todayIso = useMemo(() => {
    const now = new Date();
    return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(
      now.getDate()
    ).padStart(2, '0')}`;
  }, []);

  const filteredTrips = useMemo(() => {
    return trips.filter((t) =>
      filter === 'upcoming' ? t.end_date >= todayIso : t.end_date < todayIso
    );
  }, [trips, filter, todayIso]);

  const handleDelete = async (trip: MergedTripCard, e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const ok = window.confirm(`Delete "${trip.title}"? This removes it from your trip list.`);
    if (!ok) return;

    setDeletingId(trip.id);
    try {
      try {
        await deleteTrip(trip.id);
      } catch {
        // Still remove locally if offline or guest trip already gone
        await offlineStore.removeTrip(trip.id);
      }
      removeGuestTripId(trip.id);
      setTrips((prev) => prev.filter((t) => t.id !== trip.id));
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-ink dark:text-night-ink">
            Your Trips
          </h1>
          <p className="text-sm text-muted dark:text-night-muted">
            {user
              ? 'Synced to your account and cached on this device.'
              : 'Saved locally on this device. Sign in anytime to sync across devices.'}
          </p>
        </div>
        <Link
          to="/plan"
          className="inline-flex items-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-4 py-2.5 text-sm transition min-h-[44px]"
        >
          <Compass className="w-4 h-4" />
          Plan trip
        </Link>
      </header>

      {/* Upcoming / Past Segmented Control */}
      <div className="inline-flex rounded-xl bg-surface dark:bg-night-surface p-1 border border-stoneLine dark:border-night-border">
        {(['upcoming', 'past'] as const).map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setFilter(tab)}
            className={`px-4 py-2 rounded-lg text-sm font-semibold capitalize transition min-h-[40px] ${
              filter === tab
                ? 'bg-tealfold text-white shadow-sm'
                : 'text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink'
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      {errorMsg && (
        <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/15 border border-terracotta/30 px-4 py-3 text-sm text-terracotta dark:text-terracotta-bright">
          {errorMsg}
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {Array.from({ length: 2 }).map((_, i) => (
            <div
              key={i}
              className="h-40 rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border animate-pulse"
            />
          ))}
        </div>
      ) : filteredTrips.length === 0 ? (
        <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-10 text-center space-y-4">
          <div className="w-12 h-12 rounded-2xl bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center mx-auto">
            <Briefcase className="w-6 h-6" />
          </div>
          <div className="space-y-1">
            <h2 className="text-base font-bold text-ink dark:text-night-ink">
              {filter === 'upcoming' ? 'No upcoming trips yet' : 'No past trips yet'}
            </h2>
            <p className="text-sm text-muted dark:text-night-muted max-w-sm mx-auto">
              Build a walkable, weather-aware itinerary in seconds — it automatically caches for offline travel.
            </p>
          </div>
          <Link
            to="/plan"
            className="inline-flex items-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-5 py-3 text-sm transition min-h-[44px]"
          >
            <Compass className="w-4 h-4" />
            Plan your first trip
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {filteredTrips.map((trip) => (
            <div
              key={trip.id}
              onClick={() => navigate(`/trips/${trip.id}`)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  navigate(`/trips/${trip.id}`);
                }
              }}
              className="group rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border hover:border-tealfold/70 shadow-card p-5 space-y-3.5 transition cursor-pointer"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h2 className="text-base font-bold text-ink dark:text-night-ink group-hover:text-tealfold dark:group-hover:text-tealfold-bright transition truncate">
                    {trip.title}
                  </h2>
                  <p className="text-xs text-muted dark:text-night-muted flex items-center gap-1.5 mt-1">
                    <Calendar className="w-3.5 h-3.5 shrink-0" />
                    <span>{formatDateSpan(trip.start_date, trip.end_date)}</span>
                    <span>·</span>
                    <span className="capitalize">{trip.pace}</span>
                  </p>
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  {trip.is_public_share && trip.share_slug && (
                    <Link
                      to={`/s/${trip.share_slug}`}
                      onClick={(e) => e.stopPropagation()}
                      title="Open public share link"
                      className="p-2 rounded-lg text-tealfold dark:text-tealfold-bright hover:bg-paper dark:hover:bg-night transition"
                    >
                      <Globe className="w-4 h-4" />
                    </Link>
                  )}
                  <button
                    type="button"
                    disabled={deletingId === trip.id}
                    onClick={(e) => handleDelete(trip, e)}
                    aria-label={`Delete ${trip.title}`}
                    className="p-2 rounded-lg text-muted hover:text-terracotta dark:hover:text-terracotta-bright hover:bg-paper dark:hover:bg-night transition"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                {trip.savedOffline && (
                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
                    <HardDrive className="w-3 h-3" />
                    Saved offline
                  </span>
                )}
                {trip.stopCount != null && (
                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-paper dark:bg-night border border-stoneLine dark:border-night-border text-ink dark:text-night-ink">
                    <MapPin className="w-3 h-3 text-muted" />
                    {trip.stopCount} stops
                  </span>
                )}
                {trip.routeScore != null && (
                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-paper dark:bg-night border border-stoneLine dark:border-night-border text-ink dark:text-night-ink">
                    <Gauge className="w-3 h-3 text-tealfold dark:text-tealfold-bright" />
                    Score {trip.routeScore}
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
