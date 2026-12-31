import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type {
  DestinationDetailResponse,
  DestinationListItem,
  TripDetailResponse,
  TripItemUpdate,
  ChecklistItemUpdate,
} from '../types';

export type SyncStatus = 'synced' | 'pending';

export interface StoredTripRecord {
  id: string;
  trip: TripDetailResponse;
  savedAt: string;
  syncStatus: SyncStatus;
}

export interface StoredDestinationRecord {
  slug: string;
  summary: DestinationListItem;
  detail?: DestinationDetailResponse;
  savedAt: string;
}

export type PendingOp =
  | {
      id: string;
      tripId: string;
      kind: 'patch_item';
      itemId: string;
      patch: TripItemUpdate;
      createdAt: string;
    }
  | {
      id: string;
      tripId: string;
      kind: 'patch_checklist';
      itemId: string;
      patch: ChecklistItemUpdate;
      createdAt: string;
    }
  | {
      id: string;
      tripId: string;
      kind: 'add_checklist';
      tempId: string;
      label: string;
      createdAt: string;
    }
  | {
      id: string;
      tripId: string;
      kind: 'delete_checklist';
      itemId: string;
      createdAt: string;
    };

interface DayfoldDB extends DBSchema {
  destinations: {
    key: string;
    value: StoredDestinationRecord;
  };
  trips: {
    key: string;
    value: StoredTripRecord;
  };
  pendingOps: {
    key: string;
    value: PendingOp;
  };
}

const DB_NAME = 'dayfold-offline-v1';
const DB_VERSION = 1;

let dbPromise: Promise<IDBPDatabase<DayfoldDB>> | null = null;

function getDb(): Promise<IDBPDatabase<DayfoldDB>> {
  if (!dbPromise) {
    dbPromise = openDB<DayfoldDB>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains('destinations')) {
          db.createObjectStore('destinations', { keyPath: 'slug' });
        }
        if (!db.objectStoreNames.contains('trips')) {
          db.createObjectStore('trips', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('pendingOps')) {
          db.createObjectStore('pendingOps', { keyPath: 'id' });
        }
      },
    });
  }
  return dbPromise;
}

export const offlineStore = {
  async saveDestinations(list: DestinationListItem[]): Promise<void> {
    try {
      const db = await getDb();
      const tx = db.transaction('destinations', 'readwrite');
      const now = new Date().toISOString();
      for (const item of list) {
        const existing = await tx.store.get(item.slug);
        await tx.store.put({
          slug: item.slug,
          summary: item,
          detail: existing?.detail,
          savedAt: now,
        });
      }
      await tx.done;
    } catch {
      // Ignore IndexedDB quota/privacy mode errors gracefully
    }
  },

  async saveDestinationDetail(detail: DestinationDetailResponse): Promise<void> {
    try {
      const db = await getDb();
      const summary: DestinationListItem = {
        slug: detail.slug,
        name: detail.name,
        country_code: detail.country_code,
        admin_region: detail.admin_region,
        timezone: detail.timezone,
        center_lat: detail.center_lat,
        center_lon: detail.center_lon,
        poi_count: detail.poi_count,
        is_solo_enabled: detail.is_solo_enabled,
      };
      await db.put('destinations', {
        slug: detail.slug,
        summary,
        detail,
        savedAt: new Date().toISOString(),
      });
    } catch {
      // Ignore gracefully
    }
  },

  async getDestinations(): Promise<DestinationListItem[]> {
    try {
      const db = await getDb();
      const all = await db.getAll('destinations');
      return all
        .map((r) => r.summary)
        .sort((a, b) => a.name.localeCompare(b.name));
    } catch {
      return [];
    }
  },

  async getDestinationDetail(slug: string): Promise<DestinationDetailResponse | null> {
    try {
      const db = await getDb();
      const rec = await db.get('destinations', slug);
      return rec?.detail ?? null;
    } catch {
      return null;
    }
  },

  async saveTrip(
    trip: TripDetailResponse,
    syncStatus: SyncStatus = 'synced'
  ): Promise<void> {
    try {
      const db = await getDb();
      await db.put('trips', {
        id: trip.id,
        trip,
        savedAt: new Date().toISOString(),
        syncStatus,
      });
    } catch {
      // Ignore gracefully
    }
  },

  async getTrip(tripId: string): Promise<StoredTripRecord | null> {
    try {
      const db = await getDb();
      return (await db.get('trips', tripId)) ?? null;
    } catch {
      return null;
    }
  },

  async getAllTrips(): Promise<StoredTripRecord[]> {
    try {
      const db = await getDb();
      const all = await db.getAll('trips');
      return all.sort(
        (a, b) =>
          new Date(b.trip.updated_at || b.savedAt).getTime() -
          new Date(a.trip.updated_at || a.savedAt).getTime()
      );
    } catch {
      return [];
    }
  },

  async removeTrip(tripId: string): Promise<void> {
    try {
      const db = await getDb();
      await db.delete('trips', tripId);
    } catch {
      // Ignore gracefully
    }
  },

  async queueOp(op: PendingOp): Promise<void> {
    try {
      const db = await getDb();
      await db.put('pendingOps', op);
    } catch {
      // Ignore gracefully
    }
  },

  async getPendingOps(tripId?: string): Promise<PendingOp[]> {
    try {
      const db = await getDb();
      const all = await db.getAll('pendingOps');
      const sorted = all.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
      return tripId ? sorted.filter((op) => op.tripId === tripId) : sorted;
    } catch {
      return [];
    }
  },

  async removePendingOp(opId: string): Promise<void> {
    try {
      const db = await getDb();
      await db.delete('pendingOps', opId);
    } catch {
      // Ignore gracefully
    }
  },

  async getStorageUsage(): Promise<{ tripCount: number; destinationCount: number; pendingCount: number; approxKb: number }> {
    try {
      const db = await getDb();
      const [trips, destinations, pendingOps] = await Promise.all([
        db.getAll('trips'),
        db.getAll('destinations'),
        db.getAll('pendingOps'),
      ]);
      const serializedBytes =
        new Blob([JSON.stringify(trips)]).size +
        new Blob([JSON.stringify(destinations)]).size +
        new Blob([JSON.stringify(pendingOps)]).size;
      return {
        tripCount: trips.length,
        destinationCount: destinations.length,
        pendingCount: pendingOps.length,
        approxKb: Math.max(0, Math.round(serializedBytes / 1024)),
      };
    } catch {
      return { tripCount: 0, destinationCount: 0, pendingCount: 0, approxKb: 0 };
    }
  },

  async clearAll(): Promise<void> {
    try {
      const db = await getDb();
      await Promise.all([
        db.clear('trips'),
        db.clear('destinations'),
        db.clear('pendingOps'),
      ]);
    } catch {
      // Ignore gracefully
    }
  },
};
