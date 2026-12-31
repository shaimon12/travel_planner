import axios, { type AxiosRequestConfig } from 'axios';
import type {
  AccountDeleteRequest,
  AccountDeleteResponse,
  BlockCreate,
  BlockedUserResponse,
  ChecklistItemCreate,
  ChecklistItemUpdate,
  ConsentCreate,
  ConsentResponse,
  DestinationDetailResponse,
  DestinationListItem,
  HangoutCreate,
  HangoutListResponse,
  HangoutResponse,
  KeywordFilterResponse,
  MySafetyReportItem,
  PublicDeletionRequestCreate,
  PublicDeletionRequestResponse,
  PublicSharedTripResponse,
  SafetyReportCreate,
  SafetyReportResponse,
  SoloOnboardingRequest,
  SoloProfileResponse,
  SoloProfileUpdate,
  TokenResponse,
  TravelIntentWindowCreate,
  TravelIntentWindowResponse,
  TripChecklistItemResponse,
  TripCreate,
  TripDetailResponse,
  TripItemResponse,
  TripItemUpdate,
  TripRemixRequest,
  TripResponse,
  TripUpdate,
  UserResponse,
  WeatherSyncResponse,
} from '../types';
import { offlineStore } from './offlineStore';

const RAW_API_URL = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '');

if (import.meta.env.PROD && !RAW_API_URL) {
  console.warn(
    '[Dayfold] VITE_API_URL is not set in production; API requests will target same-origin /api.'
  );
}

const BASE_URL = RAW_API_URL ? `${RAW_API_URL}/api` : '/api';

export const TOKEN_STORAGE_KEY = 'dayfold_token';
export const USER_STORAGE_KEY = 'dayfold_user';
export const GUEST_TRIPS_STORAGE_KEY = 'dayfold_guest_trip_ids';

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function onUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => unauthorizedListeners.delete(listener);
}

const api = axios.create({
  baseURL: BASE_URL,
  timeout: 45000,
  headers: {
    'Content-Type': 'application/json',
  },
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const statusCode = error?.response?.status;
    const reqUrl: string = error?.config?.url || '';
    const isAuthCredentialCall =
      reqUrl.includes('/auth/login') || reqUrl.includes('/auth/register');

    if (statusCode === 401 && !isAuthCredentialCall) {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
      localStorage.removeItem(USER_STORAGE_KEY);
      unauthorizedListeners.forEach((fn) => fn());
    }
    return Promise.reject(error);
  }
);

/**
 * Helper to trigger a gentle notice when cold starts take longer than thresholdMs (default 3.5s).
 */
export async function withSlowRequestNotice<T>(
  fn: () => Promise<T>,
  onSlow: (isSlow: boolean) => void,
  thresholdMs = 3500
): Promise<T> {
  let triggered = false;
  const timer = window.setTimeout(() => {
    triggered = true;
    onSlow(true);
  }, thresholdMs);

  try {
    return await fn();
  } finally {
    window.clearTimeout(timer);
    if (triggered) {
      onSlow(false);
    }
  }
}

export function extractErrorMessage(err: unknown, fallback = 'Something went wrong. Please try again.'): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail) && detail.length > 0 && detail[0]?.msg) {
      return String(detail[0].msg);
    }
    if (!err.response && typeof navigator !== 'undefined' && !navigator.onLine) {
      return 'You appear to be offline. Cached itineraries remain available.';
    }
  }
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

// --- Destinations ---

export async function listDestinations(): Promise<DestinationListItem[]> {
  const { data } = await api.get<DestinationListItem[]>('/destinations');
  void offlineStore.saveDestinations(data);
  return data;
}

export async function getDestination(slug: string): Promise<DestinationDetailResponse> {
  const { data } = await api.get<DestinationDetailResponse>(
    `/destinations/${encodeURIComponent(slug)}`
  );
  void offlineStore.saveDestinationDetail(data);
  return data;
}

// --- Trips ---

export async function createTrip(payload: TripCreate): Promise<TripDetailResponse> {
  const { data } = await api.post<TripDetailResponse>('/trips', payload);
  await offlineStore.saveTrip(data, 'synced');
  return data;
}

export async function listTrips(): Promise<TripResponse[]> {
  const { data } = await api.get<TripResponse[]>('/trips');
  return data;
}

export async function getTrip(tripId: string): Promise<TripDetailResponse> {
  const { data } = await api.get<TripDetailResponse>(
    `/trips/${encodeURIComponent(tripId)}`
  );
  await offlineStore.saveTrip(data, 'synced');
  return data;
}

export async function patchTrip(
  tripId: string,
  patch: TripUpdate
): Promise<TripDetailResponse> {
  const { data } = await api.patch<TripDetailResponse>(
    `/trips/${encodeURIComponent(tripId)}`,
    patch
  );
  await offlineStore.saveTrip(data, 'synced');
  return data;
}

export async function deleteTrip(tripId: string): Promise<void> {
  await api.delete(`/trips/${encodeURIComponent(tripId)}`);
  await offlineStore.removeTrip(tripId);
}

export async function syncTripWeather(
  tripId: string,
  apply = false
): Promise<WeatherSyncResponse> {
  const { data } = await api.post<WeatherSyncResponse>(
    `/trips/${encodeURIComponent(tripId)}/weather-sync`,
    { apply },
    { params: { apply } }
  );
  await offlineStore.saveTrip(data.trip, 'synced');
  return data;
}

export async function patchTripItem(
  tripId: string,
  itemId: string,
  patch: TripItemUpdate
): Promise<TripItemResponse> {
  const { data } = await api.patch<TripItemResponse>(
    `/trips/${encodeURIComponent(tripId)}/items/${encodeURIComponent(itemId)}`,
    patch
  );
  return data;
}

export async function addChecklistItem(
  tripId: string,
  payload: ChecklistItemCreate
): Promise<TripChecklistItemResponse> {
  const { data } = await api.post<TripChecklistItemResponse>(
    `/trips/${encodeURIComponent(tripId)}/checklist`,
    payload
  );
  return data;
}

export async function patchChecklistItem(
  tripId: string,
  itemId: string,
  patch: ChecklistItemUpdate
): Promise<TripChecklistItemResponse> {
  const { data } = await api.patch<TripChecklistItemResponse>(
    `/trips/${encodeURIComponent(tripId)}/checklist/${encodeURIComponent(itemId)}`,
    patch
  );
  return data;
}

export async function deleteChecklistItem(
  tripId: string,
  itemId: string
): Promise<void> {
  await api.delete(
    `/trips/${encodeURIComponent(tripId)}/checklist/${encodeURIComponent(itemId)}`
  );
}

export async function downloadTripIcs(tripId: string, filenameSlug?: string | null): Promise<void> {
  const config: AxiosRequestConfig = { responseType: 'blob' };
  const res = await api.get<Blob>(
    `/trips/${encodeURIComponent(tripId)}/export.ics`,
    config
  );
  const blobUrl = window.URL.createObjectURL(res.data);
  const link = document.createElement('a');
  link.href = blobUrl;
  link.download = `dayfold-${filenameSlug || tripId.slice(0, 8)}.ics`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(blobUrl);
}

/**
 * Replays queued offline edits for a given trip once connectivity returns.
 */
export async function replayPendingOps(tripId: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && !navigator.onLine) return false;
  const ops = await offlineStore.getPendingOps(tripId);
  if (ops.length === 0) return false;

  let replayedAny = false;
  for (const op of ops) {
    try {
      if (op.kind === 'patch_item') {
        await patchTripItem(op.tripId, op.itemId, op.patch);
      } else if (op.kind === 'patch_checklist') {
        await patchChecklistItem(op.tripId, op.itemId, op.patch);
      } else if (op.kind === 'add_checklist') {
        await addChecklistItem(op.tripId, { label: op.label, is_done: false });
      } else if (op.kind === 'delete_checklist') {
        await deleteChecklistItem(op.tripId, op.itemId);
      }
      await offlineStore.removePendingOp(op.id);
      replayedAny = true;
    } catch (err) {
      if (axios.isAxiosError(err) && !err.response) {
        // Still offline — stop replaying for now
        break;
      }
      // Drop stale/invalid op (e.g. deleted item) so queue doesn't jam
      await offlineStore.removePendingOp(op.id);
    }
  }
  return replayedAny;
}

// --- Public Share & Remix ---

export async function getSharedTrip(slug: string): Promise<PublicSharedTripResponse> {
  const { data } = await api.get<PublicSharedTripResponse>(
    `/share/${encodeURIComponent(slug)}`
  );
  return data;
}

export async function remixSharedTrip(
  slug: string,
  payload: TripRemixRequest
): Promise<TripDetailResponse> {
  const { data } = await api.post<TripDetailResponse>(
    `/share/${encodeURIComponent(slug)}/remix`,
    payload
  );
  await offlineStore.saveTrip(data, 'synced');
  return data;
}

// --- Auth & Account Compliance ---

export async function registerUser(payload: {
  email: string;
  password: string;
  display_name?: string;
  guest_trip_id?: string | null;
  accepted_policies?: boolean;
  policy_version?: string;
  source_platform?: 'web' | 'ios' | 'android';
}): Promise<TokenResponse> {
  const { data } = await api.post<TokenResponse>('/auth/register', payload);
  return data;
}

export async function loginUser(payload: {
  email: string;
  password: string;
}): Promise<TokenResponse> {
  const { data } = await api.post<TokenResponse>('/auth/login', payload);
  return data;
}

export async function fetchCurrentUser(): Promise<UserResponse> {
  const { data } = await api.get<UserResponse>('/auth/me');
  return data;
}

export async function logConsent(payload: ConsentCreate): Promise<ConsentResponse> {
  const { data } = await api.post<ConsentResponse>('/auth/consent', payload);
  return data;
}

export async function deleteAccount(
  payload: AccountDeleteRequest
): Promise<AccountDeleteResponse> {
  const { data } = await api.delete<AccountDeleteResponse>('/auth/account', {
    data: payload,
  });
  return data;
}

export async function submitPublicDeletionRequest(
  payload: PublicDeletionRequestCreate
): Promise<PublicDeletionRequestResponse> {
  const { data } = await api.post<PublicDeletionRequestResponse>(
    '/account/deletion-request',
    payload
  );
  return data;
}

// --- Solo Meetups & Double-Blind Overlap ---

export async function getSoloProfile(): Promise<SoloProfileResponse> {
  const { data } = await api.get<SoloProfileResponse>('/solo/profile');
  return data;
}

export async function completeSoloOnboarding(
  payload: SoloOnboardingRequest
): Promise<SoloProfileResponse> {
  const { data } = await api.post<SoloProfileResponse>('/solo/onboarding', payload);
  return data;
}

export async function updateSoloProfile(
  patch: SoloProfileUpdate
): Promise<SoloProfileResponse> {
  const { data } = await api.patch<SoloProfileResponse>('/solo/profile', patch);
  return data;
}

export async function listTravelWindows(): Promise<TravelIntentWindowResponse[]> {
  const { data } = await api.get<TravelIntentWindowResponse[]>('/solo/windows');
  return data;
}

export async function createTravelWindow(
  payload: TravelIntentWindowCreate
): Promise<TravelIntentWindowResponse> {
  const { data } = await api.post<TravelIntentWindowResponse>('/solo/windows', payload);
  return data;
}

export async function deleteTravelWindow(windowId: string): Promise<void> {
  await api.delete(`/solo/windows/${encodeURIComponent(windowId)}`);
}

export async function listPublicHangouts(
  destinationSlug: string
): Promise<HangoutListResponse> {
  const { data } = await api.get<HangoutListResponse>('/solo/hangouts', {
    params: { destination_slug: destinationSlug },
  });
  return data;
}

export async function createPublicHangout(
  payload: HangoutCreate
): Promise<HangoutResponse> {
  const { data } = await api.post<HangoutResponse>('/solo/hangouts', payload);
  return data;
}

export async function joinPublicHangout(hangoutId: string): Promise<HangoutResponse> {
  const { data } = await api.post<HangoutResponse>(
    `/solo/hangouts/${encodeURIComponent(hangoutId)}/join`
  );
  return data;
}

export async function leavePublicHangout(hangoutId: string): Promise<HangoutResponse> {
  const { data } = await api.post<HangoutResponse>(
    `/solo/hangouts/${encodeURIComponent(hangoutId)}/leave`
  );
  return data;
}

// --- Trust & Safety ---

export async function listBlockedUsers(): Promise<BlockedUserResponse[]> {
  const { data } = await api.get<BlockedUserResponse[]>('/safety/blocks');
  return data;
}

export async function blockUser(payload: BlockCreate): Promise<BlockedUserResponse> {
  const { data } = await api.post<BlockedUserResponse>('/safety/blocks', payload);
  return data;
}

export async function unblockUser(blockedUserId: string): Promise<void> {
  await api.delete(`/safety/blocks/${encodeURIComponent(blockedUserId)}`);
}

export async function listKeywordFilters(): Promise<KeywordFilterResponse[]> {
  const { data } = await api.get<KeywordFilterResponse[]>('/safety/keywords');
  return data;
}

export async function addKeywordFilter(keyword: string): Promise<KeywordFilterResponse> {
  const { data } = await api.post<KeywordFilterResponse>('/safety/keywords', { keyword });
  return data;
}

export async function deleteKeywordFilter(filterId: string): Promise<void> {
  await api.delete(`/safety/keywords/${encodeURIComponent(filterId)}`);
}

export async function submitSafetyReport(
  payload: SafetyReportCreate
): Promise<SafetyReportResponse> {
  const { data } = await api.post<SafetyReportResponse>('/safety/reports', payload);
  return data;
}

export async function listMySafetyReports(): Promise<MySafetyReportItem[]> {
  const { data } = await api.get<MySafetyReportItem[]>('/safety/reports/mine');
  return data;
}

export default api;
