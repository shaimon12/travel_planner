export type Pace = 'relaxed' | 'balanced' | 'packed';
export type TransportMode = 'walking' | 'transit' | 'driving' | 'mixed';
export type ItemStatus = 'planned' | 'visited' | 'skipped';
export type IndoorBias = 'auto' | 'more_indoor' | 'more_outdoor';
export type ThemePreference = 'system' | 'light' | 'dark';

export interface WeatherSummary {
  forecast_date?: string;
  temp_max_c?: number;
  temp_min_c?: number;
  precip_mm?: number;
  precip_prob_pct?: number;
  weather_code?: number | null;
  wind_max_kph?: number;
  is_rain_heavy?: boolean;
  is_extreme_heat?: boolean;
  is_seasonal_baseline?: boolean;
  condition_label?: string;
  weather_badge?: string;
}

export interface DestinationListItem {
  slug: string;
  name: string;
  country_code: string;
  admin_region: string | null;
  timezone: string;
  center_lat: number;
  center_lon: number;
  poi_count: number;
  is_solo_enabled: boolean;
}

export interface DestinationDetailResponse extends DestinationListItem {
  default_radius_m: number;
  category_counts: Record<string, number>;
  weather_preview: WeatherSummary[];
}

export interface TripPreferences {
  interests?: string[];
  avoid_categories?: string[];
  indoor_bias?: IndoorBias;
  notes?: string;
  [key: string]: unknown;
}

export interface TripCreate {
  destination_slug?: string;
  destination_id?: string;
  start_date: string;
  end_date: string;
  pace: Pace;
  transport_mode: TransportMode;
  title?: string;
  preferences?: TripPreferences;
  apply_weather_swaps?: boolean;
  seed?: number;
}

export interface TripUpdate {
  title?: string;
  is_public_share?: boolean;
  notes?: string;
  client_rev?: number;
}

export interface TripItemUpdate {
  is_locked?: boolean;
  status?: ItemStatus;
  user_note?: string;
  position?: number;
}

export interface ChecklistItemCreate {
  label: string;
  is_done?: boolean;
}

export interface ChecklistItemUpdate {
  label?: string;
  is_done?: boolean;
}

export interface WeatherSwapDiffItem {
  from_day_index: number;
  to_day_index: number;
  from_date: string;
  to_date: string;
  reason: string;
  before_indoor_ratios: Record<string, number>;
  after_indoor_ratios: Record<string, number>;
  note: string;
}

export interface DayMetricsResponse {
  total_travel_min: number;
  total_distance_km: number;
  indoor_ratio: number;
  stop_count: number;
  area_label: string;
  weather_badge: string;
}

export interface TripMetricsResponse {
  route_efficiency_score: number;
  total_distance_km: number;
  total_travel_min: number;
  outdoor_days: number;
  indoor_days: number;
  total_stops: number;
  packing_checklist: string[];
}

export interface TripItemResponse {
  id: string;
  trip_day_id: string;
  poi_id: string | null;
  poi_name_snapshot: string;
  category_snapshot: string;
  indoor_outdoor_snap: string;
  lat_snapshot: number;
  lon_snapshot: number;
  position: number;
  start_time_local: string | null;
  end_time_local: string | null;
  travel_from_prev_sec: number | null;
  travel_mode_from_prev: string | null;
  is_locked: boolean;
  status: ItemStatus | string;
  user_note: string | null;
  updated_at: string;
}

export interface TripDayResponse {
  id: string;
  trip_id: string;
  day_index: number;
  trip_date: string;
  cluster_lat: number | null;
  cluster_lon: number | null;
  area_label: string | null;
  indoor_ratio: number | string | null;
  weather_summary_json: WeatherSummary | null;
  swapped_from_day_index: number | null;
  weather_swap_note: string | null;
  notes: string | null;
  updated_at: string;
  metrics: DayMetricsResponse | null;
  items: TripItemResponse[];
}

export interface TripChecklistItemResponse {
  id: string;
  trip_id: string;
  label: string;
  source: 'weather_auto' | 'user' | string;
  is_done: boolean;
  updated_at: string;
}

export interface TripResponse {
  id: string;
  user_id: string | null;
  is_guest: boolean;
  destination_id: string;
  title: string;
  start_date: string;
  end_date: string;
  pace: Pace | string;
  transport_mode: TransportMode | string;
  preferences: TripPreferences;
  solver_version: string;
  share_slug: string | null;
  is_public_share: boolean;
  forked_from_trip_id: string | null;
  fork_count: number;
  last_weather_sync_at: string | null;
  client_rev: number;
  created_at: string;
  updated_at: string;
}

export interface TripDetailResponse extends TripResponse {
  destination_slug: string | null;
  destination_name: string | null;
  notes: string | null;
  metrics: TripMetricsResponse | null;
  weather_swap_preview: WeatherSwapDiffItem[];
  days: TripDayResponse[];
  checklist_items: TripChecklistItemResponse[];
}

export interface WeatherSyncResponse {
  trip_id: string;
  applied: boolean;
  client_rev: number;
  swap_diff: WeatherSwapDiffItem[];
  trip: TripDetailResponse;
}

export interface PublicDestinationSummary {
  slug: string;
  name: string;
  country_code: string;
  timezone: string;
  center_lat: number;
  center_lon: number;
}

export interface PublicTripItemResponse {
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
  status: string;
}

export interface PublicTripDayResponse {
  day_index: number;
  trip_date: string;
  cluster_lat: number | null;
  cluster_lon: number | null;
  area_label: string | null;
  indoor_ratio: number | null;
  weather_summary_json: WeatherSummary | null;
  swapped_from_day_index: number | null;
  weather_swap_note: string | null;
  metrics: DayMetricsResponse;
  items: PublicTripItemResponse[];
}

export interface PublicSharedTripResponse {
  share_slug: string;
  title: string;
  destination: PublicDestinationSummary;
  start_date: string;
  end_date: string;
  pace: string;
  transport_mode: string;
  solver_version: string;
  fork_count: number;
  metrics: TripMetricsResponse;
  days: PublicTripDayResponse[];
  attribution: string;
}

export interface TripRemixRequest {
  start_date?: string;
  end_date?: string;
  pace?: Pace;
  transport_mode?: TransportMode;
  title?: string;
  seed?: number;
}

export interface UserResponse {
  id: string;
  email: string | null;
  display_name: string;
  handle: string | null;
  role: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: UserResponse;
}

export type ConsentType =
  | 'tos'
  | 'privacy_policy'
  | 'community_guidelines'
  | 'age_18_plus_attestation'
  | 'solo_matching_opt_in'
  | 'push_notifications';

export interface ConsentCreate {
  consent_type: ConsentType;
  policy_version?: string;
  source_platform?: 'web' | 'ios' | 'android';
}

export interface ConsentResponse {
  id: string;
  consent_type: string;
  policy_version: string;
  source_platform: string;
  accepted_at: string;
}

export interface AccountDeleteRequest {
  password?: string;
  confirm_text: string;
  requested_via?: 'in_app_ios' | 'in_app_android' | 'web_form';
}

export interface AccountDeleteResponse {
  status: string;
  deletion_request_id: string;
  message: string;
}

export interface PublicDeletionRequestCreate {
  email: string;
  notes?: string;
}

export interface PublicDeletionRequestResponse {
  status: string;
  message: string;
}

// --- Solo Meetups & Double-Blind Overlap ---

export type DMPreference = 'after_shared_hangout' | 'mutual_opt_in' | 'disabled';
export type VisibilityStatus = 'active' | 'paused' | 'shadow_hidden';
export type OverlapState = 'below_threshold' | 'threshold_met';
export type HangoutCategory = 'coffee' | 'walk' | 'museum' | 'food' | 'daytrip' | 'other';

export interface SoloProfileResponse {
  user_id: string;
  is_18_plus: boolean;
  age_verification_method: string | null;
  age_verified_at: string | null;
  is_enabled: boolean;
  bio_short: string | null;
  languages: string[];
  travel_style_tags: string[];
  dm_preference: DMPreference | string;
  visibility_status: VisibilityStatus | string;
  updated_at: string | null;
}

export interface SoloOnboardingRequest {
  confirm_18_plus: boolean;
  accept_community_guidelines: boolean;
  policy_version?: string;
  source_platform?: 'web' | 'ios' | 'android';
  bio_short?: string | null;
  languages?: string[];
  travel_style_tags?: string[];
  dm_preference?: DMPreference;
}

export interface SoloProfileUpdate {
  is_enabled?: boolean;
  bio_short?: string | null;
  languages?: string[];
  travel_style_tags?: string[];
  dm_preference?: DMPreference;
  visibility_status?: 'active' | 'paused';
}

export interface TravelIntentWindowCreate {
  destination_slug: string;
  start_date: string;
  end_date: string;
  trip_id?: string | null;
  notify_on_threshold?: boolean;
}

export interface TravelIntentWindowResponse {
  id: string;
  destination_id: string;
  destination_slug: string;
  destination_name: string;
  is_solo_enabled: boolean;
  trip_id: string | null;
  start_date: string;
  end_date: string;
  opt_in_matching: boolean;
  notify_on_threshold: boolean;
  status: string;
  created_at: string;
  overlap_state: OverlapState;
  anonymized_count: number | null;
  threshold: number;
  display_label: string;
}

export interface HangoutCreate {
  destination_slug: string;
  title: string;
  description?: string | null;
  category: HangoutCategory;
  public_venue_name: string;
  meeting_area_label: string;
  venue_lat?: number | null;
  venue_lon?: number | null;
  starts_at: string;
  ends_at: string;
  max_attendees: number;
}

export interface HangoutResponse {
  id: string;
  destination_id: string;
  destination_slug: string;
  destination_name: string;
  creator_user_id: string | null;
  host_display_name: string;
  title: string;
  description: string | null;
  category: HangoutCategory | string;
  public_venue_name: string;
  meeting_area_label: string;
  venue_lat: number | null;
  venue_lon: number | null;
  starts_at: string;
  ends_at: string;
  max_attendees: number;
  attendee_count: number;
  is_joined: boolean;
  is_host: boolean;
  status: string;
  created_at: string;
}

export interface HangoutListResponse {
  destination_slug: string;
  destination_name: string;
  destination_solo_enabled: boolean;
  hangouts: HangoutResponse[];
}

// --- Trust & Safety ---

export type ReportTargetType = 'user' | 'hangout' | 'message' | 'solo_profile';
export type ReportReason =
  | 'csae_suspected'
  | 'underage_user'
  | 'harassment'
  | 'hate_or_explicit'
  | 'unsafe_meetup'
  | 'spam_scam'
  | 'impersonation'
  | 'other';

export interface BlockCreate {
  blocked_user_id?: string;
  handle?: string;
}

export interface BlockedUserResponse {
  blocked_user_id: string;
  display_name: string;
  handle: string | null;
  created_at: string;
  locked_dm_threads?: number;
}

export interface KeywordFilterResponse {
  id: string;
  keyword: string;
  created_at: string;
}

export interface SafetyReportCreate {
  target_type: ReportTargetType;
  target_id: string;
  reason: ReportReason;
  reporter_notes?: string;
  reported_user_id?: string;
}

export interface SafetyReportResponse {
  id: string;
  target_type: string;
  target_id: string;
  reason: string;
  severity: string;
  status: string;
  sla_due_at: string | null;
  created_at: string;
}

export interface MySafetyReportItem {
  id: string;
  target_type: string;
  reason: string;
  severity: string;
  status: string;
  created_at: string;
}
