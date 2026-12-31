import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Ban,
  CalendarRange,
  CheckCircle2,
  Clock,
  Coffee,
  EyeOff,
  Flag,
  LogIn,
  MapPin,
  MoreVertical,
  PauseCircle,
  PlayCircle,
  Plus,
  Shield,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  UserCheck,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import {
  SafetyControlsSheet,
  type ReportContextPreset,
} from '../components/SafetyControlsSheet';
import {
  blockUser,
  completeSoloOnboarding,
  createPublicHangout,
  createTravelWindow,
  deleteTravelWindow,
  extractErrorMessage,
  getSoloProfile,
  getTrip,
  joinPublicHangout,
  leavePublicHangout,
  listDestinations,
  listPublicHangouts,
  listTravelWindows,
  listTrips,
  updateSoloProfile,
} from '../services/api';
import { offlineStore } from '../services/offlineStore';
import type {
  DMPreference,
  DestinationListItem,
  HangoutCategory,
  HangoutResponse,
  SoloProfileResponse,
  TravelIntentWindowResponse,
  TripResponse,
} from '../types';

const PRINCIPLES = [
  {
    icon: EyeOff,
    title: 'Opt-in only — off by default',
    body: 'Solo Meetups never activates automatically. Your trips stay private unless you explicitly opt in for a specific destination window.',
  },
  {
    icon: CalendarRange,
    title: 'City & date buckets only',
    body: 'Matching uses only your destination city and overlapping travel dates. Dayfold never collects live GPS location or hotel addresses.',
  },
  {
    icon: Coffee,
    title: 'Small public venues first',
    body: 'Meetups start in small-group public spots like cafes, museum lobbies, or walking tours — before any 1-on-1 direct messaging is unlocked.',
  },
  {
    icon: UserCheck,
    title: '18+ gated & community moderated',
    body: 'Every participant attests 18+ eligibility and agrees to community guidelines with instant blocking, reporting, and keyword filters.',
  },
];

const FALLBACK_CITIES: DestinationListItem[] = [
  { slug: 'london-gb', name: 'London', country_code: 'GB', admin_region: 'Greater London', timezone: 'Europe/London', center_lat: 51.5074, center_lon: -0.1278, poi_count: 0, is_solo_enabled: false },
  { slug: 'paris-fr', name: 'Paris', country_code: 'FR', admin_region: 'Île-de-France', timezone: 'Europe/Paris', center_lat: 48.8566, center_lon: 2.3522, poi_count: 0, is_solo_enabled: false },
  { slug: 'rome-it', name: 'Rome', country_code: 'IT', admin_region: 'Lazio', timezone: 'Europe/Rome', center_lat: 41.9028, center_lon: 12.4964, poi_count: 0, is_solo_enabled: false },
  { slug: 'sydney-au', name: 'Sydney', country_code: 'AU', admin_region: 'New South Wales', timezone: 'Australia/Sydney', center_lat: -33.8688, center_lon: 151.2093, poi_count: 0, is_solo_enabled: false },
  { slug: 'tokyo-jp', name: 'Tokyo', country_code: 'JP', admin_region: 'Tokyo', timezone: 'Asia/Tokyo', center_lat: 35.6762, center_lon: 139.6503, poi_count: 0, is_solo_enabled: false },
];

const HANGOUT_CATEGORIES: Array<{ value: HangoutCategory; label: string }> = [
  { value: 'coffee', label: 'Coffee' },
  { value: 'walk', label: 'Walk' },
  { value: 'museum', label: 'Museum' },
  { value: 'food', label: 'Food' },
  { value: 'daytrip', label: 'Daytrip' },
  { value: 'other', label: 'Other' },
];

function formatDateInput(offsetDays: number): string {
  const d = new Date();
  d.setDate(d.getDate() + offsetDays);
  return d.toISOString().slice(0, 10);
}

function formatDateRange(start: string, end: string): string {
  try {
    const s = new Date(`${start}T00:00:00`);
    const e = new Date(`${end}T00:00:00`);
    const opts: Intl.DateTimeFormatOptions = { month: 'short', day: 'numeric', year: 'numeric' };
    return `${s.toLocaleDateString(undefined, opts)} – ${e.toLocaleDateString(undefined, opts)}`;
  } catch {
    return `${start} – ${end}`;
  }
}

function formatHangoutTime(startsAt: string, endsAt: string): string {
  try {
    const s = new Date(startsAt);
    const e = new Date(endsAt);
    const datePart = s.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' });
    const startPart = s.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
    const endPart = e.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
    return `${datePart} · ${startPart}–${endPart}`;
  } catch {
    return startsAt;
  }
}

export const MeetupsPage: React.FC = () => {
  const { user, isLoading: authLoading } = useAuth();

  const [profile, setProfile] = useState<SoloProfileResponse | null>(null);
  const [destinations, setDestinations] = useState<DestinationListItem[]>(FALLBACK_CITIES);
  const [windows, setWindows] = useState<TravelIntentWindowResponse[]>([]);
  const [savedTrips, setSavedTrips] = useState<TripResponse[]>([]);
  const [cachedSlugByTripId, setCachedSlugByTripId] = useState<Record<string, string>>({});

  const [loadingPage, setLoadingPage] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Onboarding state
  const [confirm18, setConfirm18] = useState(false);
  const [acceptGuidelines, setAcceptGuidelines] = useState(false);
  const [onboardingBusy, setOnboardingBusy] = useState(false);

  // Quick Profile Editor
  const [profileEditorOpen, setProfileEditorOpen] = useState(false);
  const [bioInput, setBioInput] = useState('');
  const [languagesInput, setLanguagesInput] = useState('');
  const [tagsInput, setTagsInput] = useState('');
  const [dmPrefInput, setDmPrefInput] = useState<DMPreference>('after_shared_hangout');
  const [profileSaving, setProfileSaving] = useState(false);
  const [toggleBusy, setToggleBusy] = useState(false);

  // Add Travel Window form
  const [selectedCitySlug, setSelectedCitySlug] = useState('tokyo-jp');
  const [startDate, setStartDate] = useState(() => formatDateInput(14));
  const [endDate, setEndDate] = useState(() => formatDateInput(18));
  const [linkedTripId, setLinkedTripId] = useState<string | null>(null);
  const [windowBusy, setWindowBusy] = useState(false);

  // Hangouts state
  const [hangouts, setHangouts] = useState<HangoutResponse[]>([]);
  const [hangoutsEnabled, setHangoutsEnabled] = useState(false);
  const [hangoutsLoading, setHangoutsLoading] = useState(false);
  const [createHangoutOpen, setCreateHangoutOpen] = useState(false);
  const [hangoutTitle, setHangoutTitle] = useState('');
  const [hangoutDesc, setHangoutDesc] = useState('');
  const [hangoutCategory, setHangoutCategory] = useState<HangoutCategory>('coffee');
  const [hangoutVenue, setHangoutVenue] = useState('');
  const [hangoutArea, setHangoutArea] = useState('');
  const [hangoutDate, setHangoutDate] = useState(() => formatDateInput(2));
  const [hangoutStartTime, setHangoutStartTime] = useState('10:00');
  const [hangoutEndTime, setHangoutEndTime] = useState('12:00');
  const [hangoutMax, setHangoutMax] = useState(6);
  const [hangoutSubmitting, setHangoutSubmitting] = useState(false);
  const [openMenuHangoutId, setOpenMenuHangoutId] = useState<string | null>(null);

  // Safety Controls Sheet
  const [safetySheetOpen, setSafetySheetOpen] = useState(false);
  const [safetyInitialTab, setSafetyInitialTab] = useState<'keywords' | 'blocks' | 'report'>('keywords');
  const [reportPreset, setReportPreset] = useState<ReportContextPreset | null>(null);

  const selectedDestination = useMemo(
    () => destinations.find((d) => d.slug === selectedCitySlug) || destinations[0],
    [destinations, selectedCitySlug]
  );

  const upcomingTrips = useMemo(() => {
    const today = new Date().toISOString().slice(0, 10);
    return savedTrips.filter((t) => t.end_date >= today).slice(0, 5);
  }, [savedTrips]);

  const hydrateProfileForm = (p: SoloProfileResponse) => {
    setBioInput(p.bio_short || '');
    setLanguagesInput((p.languages || []).join(', '));
    setTagsInput((p.travel_style_tags || []).join(', '));
    const pref =
      p.dm_preference === 'mutual_opt_in' || p.dm_preference === 'disabled'
        ? p.dm_preference
        : 'after_shared_hangout';
    setDmPrefInput(pref);
  };

  const loadHangoutsForCity = async (slug: string, prof: SoloProfileResponse | null) => {
    if (!prof || !prof.is_18_plus || !prof.is_enabled) {
      setHangouts([]);
      setHangoutsEnabled(false);
      return;
    }
    setHangoutsLoading(true);
    try {
      const res = await listPublicHangouts(slug);
      setHangoutsEnabled(res.destination_solo_enabled);
      setHangouts(res.hangouts);
    } catch {
      setHangouts([]);
      setHangoutsEnabled(false);
    } finally {
      setHangoutsLoading(false);
    }
  };

  const loadSoloWorkspace = async () => {
    if (!user) return;
    setLoadingPage(true);
    setError(null);
    try {
      const [destList, soloProf, winList, tripList, offlineTrips] = await Promise.all([
        listDestinations().catch(() => FALLBACK_CITIES),
        getSoloProfile(),
        listTravelWindows().catch(() => []),
        listTrips().catch(() => []),
        offlineStore.getAllTrips().catch(() => []),
      ]);

      const activeDests: DestinationListItem[] =
        destList.length > 0 ? destList : FALLBACK_CITIES;
      setDestinations(activeDests);
      setProfile(soloProf);
      hydrateProfileForm(soloProf);
      setWindows(winList);
      setSavedTrips(tripList);

      const slugMap: Record<string, string> = {};
      for (const cached of offlineTrips) {
        if (cached.trip.destination_slug) {
          slugMap[cached.trip.id] = cached.trip.destination_slug;
        }
      }
      setCachedSlugByTripId(slugMap);

      const initialSlug =
        winList[0]?.destination_slug ||
        (activeDests.some((d) => d.slug === selectedCitySlug)
          ? selectedCitySlug
          : activeDests[0].slug);
      setSelectedCitySlug(initialSlug);

      if (soloProf.is_18_plus && soloProf.is_enabled) {
        await loadHangoutsForCity(initialSlug, soloProf);
      }
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not load Solo Meetups right now.'));
    } finally {
      setLoadingPage(false);
    }
  };

  useEffect(() => {
    if (authLoading) return;
    if (!user) {
      setProfile(null);
      setWindows([]);
      setHangouts([]);
      return;
    }
    void loadSoloWorkspace();
  }, [user, authLoading]);

  useEffect(() => {
    if (!user || !profile?.is_18_plus || !profile?.is_enabled) return;
    void loadHangoutsForCity(selectedCitySlug, profile);
  }, [selectedCitySlug, profile?.is_enabled, profile?.is_18_plus]);

  const handleCompleteOnboarding = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    if (!confirm18 || !acceptGuidelines) {
      setError('Please confirm both 18+ eligibility and the Community Guidelines.');
      return;
    }
    setOnboardingBusy(true);
    try {
      const updated = await completeSoloOnboarding({
        confirm_18_plus: true,
        accept_community_guidelines: true,
        policy_version: '2026-04',
        source_platform: 'web',
      });
      setProfile(updated);
      hydrateProfileForm(updated);
      setNotice('Solo Waitlist enabled! Add a city and travel window below.');
      const winList = await listTravelWindows().catch(() => []);
      setWindows(winList);
      await loadHangoutsForCity(selectedCitySlug, updated);
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not enable Solo Waitlist.'));
    } finally {
      setOnboardingBusy(false);
    }
  };

  const handleToggleMatching = async () => {
    if (!profile) return;
    setError(null);
    setNotice(null);
    setToggleBusy(true);
    const currentlyActive = profile.is_enabled && profile.visibility_status === 'active';
    try {
      const updated = await updateSoloProfile(
        currentlyActive
          ? { is_enabled: false, visibility_status: 'paused' }
          : { is_enabled: true, visibility_status: 'active' }
      );
      setProfile(updated);
      setNotice(
        currentlyActive
          ? 'Solo Matching paused. You will not appear in overlap counts until you resume.'
          : 'Solo Matching is active again.'
      );
      if (updated.is_enabled) {
        const winList = await listTravelWindows().catch(() => []);
        setWindows(winList);
        await loadHangoutsForCity(selectedCitySlug, updated);
      } else {
        setHangouts([]);
      }
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not update Solo Matching status.'));
    } finally {
      setToggleBusy(false);
    }
  };

  const handleSaveProfileDetails = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setProfileSaving(true);
    try {
      const parsedLangs = languagesInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .slice(0, 8);
      const parsedTags = tagsInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .slice(0, 8);
      const updated = await updateSoloProfile({
        bio_short: bioInput.trim(),
        languages: parsedLangs,
        travel_style_tags: parsedTags,
        dm_preference: dmPrefInput,
      });
      setProfile(updated);
      hydrateProfileForm(updated);
      setProfileEditorOpen(false);
      setNotice('Solo profile updated.');
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not save solo profile.'));
    } finally {
      setProfileSaving(false);
    }
  };

  const handlePrefillFromTrip = async (trip: TripResponse) => {
    setError(null);
    setStartDate(trip.start_date);
    setEndDate(trip.end_date);
    setLinkedTripId(trip.id);

    let matchedSlug = cachedSlugByTripId[trip.id];
    if (!matchedSlug) {
      const titleLower = trip.title.toLowerCase();
      const byName = destinations.find((d) =>
        titleLower.includes(d.name.toLowerCase())
      );
      if (byName) {
        matchedSlug = byName.slug;
      } else {
        try {
          const detail = await getTrip(trip.id);
          if (detail.destination_slug) {
            matchedSlug = detail.destination_slug;
          }
        } catch {
          // keep current city if offline
        }
      }
    }
    if (matchedSlug && destinations.some((d) => d.slug === matchedSlug)) {
      setSelectedCitySlug(matchedSlug);
    }
    setNotice(`Prefilled dates from "${trip.title}". Only city & dates will be shared.`);
  };

  const handleAddWindow = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    if (endDate < startDate) {
      setError('End date must be on or after start date.');
      return;
    }
    setWindowBusy(true);
    try {
      const created = await createTravelWindow({
        destination_slug: selectedCitySlug,
        start_date: startDate,
        end_date: endDate,
        trip_id: linkedTripId,
        notify_on_threshold: true,
      });
      setWindows((prev) =>
        [...prev, created].sort((a, b) => a.start_date.localeCompare(b.start_date))
      );
      setLinkedTripId(null);
      setNotice(`Added ${created.destination_name} travel window to double-blind overlap matching.`);
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not add travel window.'));
    } finally {
      setWindowBusy(false);
    }
  };

  const handleDeleteWindow = async (windowId: string) => {
    setError(null);
    setNotice(null);
    try {
      await deleteTravelWindow(windowId);
      setWindows((prev) => prev.filter((w) => w.id !== windowId));
      setNotice('Travel window removed.');
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not remove travel window.'));
    }
  };

  const handleCreateHangout = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setHangoutSubmitting(true);
    try {
      const startsAtIso = new Date(`${hangoutDate}T${hangoutStartTime}:00`).toISOString();
      const endsAtIso = new Date(`${hangoutDate}T${hangoutEndTime}:00`).toISOString();
      const created = await createPublicHangout({
        destination_slug: selectedCitySlug,
        title: hangoutTitle.trim(),
        description: hangoutDesc.trim() || undefined,
        category: hangoutCategory,
        public_venue_name: hangoutVenue.trim(),
        meeting_area_label: hangoutArea.trim(),
        starts_at: startsAtIso,
        ends_at: endsAtIso,
        max_attendees: hangoutMax,
      });
      setHangouts((prev) => [...prev, created]);
      setCreateHangoutOpen(false);
      setHangoutTitle('');
      setHangoutDesc('');
      setHangoutVenue('');
      setHangoutArea('');
      setNotice('Public hangout created!');
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not create hangout.'));
    } finally {
      setHangoutSubmitting(false);
    }
  };

  const handleJoinLeaveHangout = async (hangout: HangoutResponse) => {
    setError(null);
    setNotice(null);
    try {
      const updated = hangout.is_joined
        ? await leavePublicHangout(hangout.id)
        : await joinPublicHangout(hangout.id);
      setHangouts((prev) => prev.map((h) => (h.id === updated.id ? updated : h)));
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not update hangout attendance.'));
    }
  };

  const handleBlockHost = async (hangout: HangoutResponse) => {
    if (!hangout.creator_user_id) return;
    setOpenMenuHangoutId(null);
    setError(null);
    try {
      await blockUser({ blocked_user_id: hangout.creator_user_id });
      setHangouts((prev) =>
        prev.filter((h) => h.creator_user_id !== hangout.creator_user_id)
      );
      const refreshedWindows = await listTravelWindows().catch(() => windows);
      setWindows(refreshedWindows);
      setNotice('User blocked. Their hangouts and overlap visibility are hidden immediately.');
    } catch (err) {
      setError(extractErrorMessage(err, 'Could not block user.'));
    }
  };

  const openSafetyControls = (
    tab: 'keywords' | 'blocks' | 'report' = 'keywords',
    preset: ReportContextPreset | null = null
  ) => {
    setSafetyInitialTab(tab);
    setReportPreset(preset);
    setSafetySheetOpen(true);
  };

  const refreshAfterSafetyChange = async () => {
    const [winList] = await Promise.all([
      listTravelWindows().catch(() => windows),
      loadHangoutsForCity(selectedCitySlug, profile),
    ]);
    setWindows(winList);
  };

  const isMatchingActive = Boolean(
    profile?.is_18_plus && profile?.is_enabled && profile?.visibility_status === 'active'
  );

  // -------------------------------------------------------------------------
  // State 1: Logged-out privacy-first explainer
  // -------------------------------------------------------------------------
  if (!authLoading && !user) {
    return (
      <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
        <header className="space-y-2">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
            <Users className="w-3.5 h-3.5" />
            Double-Blind Waitlist · 18+ Opt-In
          </span>
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-ink dark:text-night-ink">
            Dayfold Solo Meetups
          </h1>
          <p className="text-sm sm:text-base text-muted dark:text-night-muted">
            Low-pressure, privacy-first coffee and museum hangouts for solo travelers visiting the same city on overlapping dates.
          </p>
        </header>

        <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 sm:p-6 space-y-4">
          <div className="space-y-2">
            <h2 className="text-base font-bold text-ink dark:text-night-ink">
              Join a city waitlist — zero hotel or GPS tracking
            </h2>
            <p className="text-sm text-muted dark:text-night-muted leading-relaxed">
              Add your destination city and travel dates. Dayfold checks for double-blind date overlaps privately and only reveals an anonymized count once enough solo travelers overlap — unlocking small public-venue hangouts city by city.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/auth"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-bold px-5 py-3 text-sm transition min-h-[44px]"
            >
              <LogIn className="w-4 h-4" />
              Sign in to join a city waitlist
            </Link>
            <Link
              to="/safety"
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-3 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[44px]"
            >
              <ShieldCheck className="w-4 h-4 text-tealfold dark:text-tealfold-bright" />
              Safety Guidelines
            </Link>
          </div>
        </section>

        <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {PRINCIPLES.map(({ icon: Icon, title, body }) => (
            <div
              key={title}
              className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-2"
            >
              <div className="w-9 h-9 rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="text-sm font-bold text-ink dark:text-night-ink">{title}</h3>
              <p className="text-xs sm:text-sm text-muted dark:text-night-muted leading-relaxed">
                {body}
              </p>
            </div>
          ))}
        </section>
      </div>
    );
  }

  // -------------------------------------------------------------------------
  // State 2: Logged-in, loading or not yet 18+ onboarded
  // -------------------------------------------------------------------------
  if (authLoading || loadingPage || !profile) {
    return (
      <div className="max-w-3xl mx-auto px-4 sm:px-6 py-10 text-center space-y-2">
        <p className="text-sm text-muted dark:text-night-muted">
          Loading Solo Meetups…
        </p>
      </div>
    );
  }

  if (!profile.is_18_plus) {
    return (
      <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
        <header className="space-y-2">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
            <UserCheck className="w-3.5 h-3.5" />
            18+ Opt-In Verification
          </span>
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-ink dark:text-night-ink">
            Enable Solo Meetups Waitlist
          </h1>
          <p className="text-sm sm:text-base text-muted dark:text-night-muted">
            Solo Meetups is strictly 18+, off by default, and uses only your city and travel date window.
          </p>
        </header>

        <form
          onSubmit={handleCompleteOnboarding}
          className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 sm:p-6 space-y-4"
        >
          {error && (
            <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-3">
            <label className="flex items-start gap-3 rounded-xl border border-stoneLine dark:border-night-border bg-paper/70 dark:bg-night/60 p-3.5 cursor-pointer">
              <input
                type="checkbox"
                checked={confirm18}
                onChange={(e) => setConfirm18(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded accent-tealfold"
              />
              <span className="text-sm text-ink dark:text-night-ink leading-snug">
                <strong>I confirm I am 18 years of age or older.</strong> Dayfold Solo Meetups is strictly for adult travelers.
              </span>
            </label>

            <label className="flex items-start gap-3 rounded-xl border border-stoneLine dark:border-night-border bg-paper/70 dark:bg-night/60 p-3.5 cursor-pointer">
              <input
                type="checkbox"
                checked={acceptGuidelines}
                onChange={(e) => setAcceptGuidelines(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded accent-tealfold"
              />
              <span className="text-sm text-ink dark:text-night-ink leading-snug">
                I agree to the{' '}
                <Link
                  to="/safety"
                  className="font-semibold text-tealfold dark:text-tealfold-bright underline"
                >
                  Dayfold Community &amp; Safety Guidelines
                </Link>
                , including meeting first in public spaces and zero tolerance for harassment or CSAE.
              </span>
            </label>
          </div>

          <button
            type="submit"
            disabled={onboardingBusy || !confirm18 || !acceptGuidelines}
            className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-bold px-5 py-3 text-sm transition min-h-[44px]"
          >
            <ShieldCheck className="w-4 h-4" />
            {onboardingBusy ? 'Enabling…' : 'Enable Solo Waitlist'}
          </button>
        </form>

        <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {PRINCIPLES.map(({ icon: Icon, title, body }) => (
            <div
              key={title}
              className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-2"
            >
              <div className="w-9 h-9 rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="text-sm font-bold text-ink dark:text-night-ink">{title}</h3>
              <p className="text-xs sm:text-sm text-muted dark:text-night-muted leading-relaxed">
                {body}
              </p>
            </div>
          ))}
        </section>
      </div>
    );
  }

  // -------------------------------------------------------------------------
  // State 3: Onboarded interactive waitlist, overlap status & public hangouts
  // -------------------------------------------------------------------------
  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <header className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
            <Users className="w-3.5 h-3.5" />
            18+ Verified · Double-Blind Matching
          </span>
          <button
            type="button"
            onClick={() => openSafetyControls('keywords', null)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-surface dark:bg-night-surface hover:border-tealfold px-3.5 py-2 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[38px]"
          >
            <Shield className="w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright" />
            Safety Controls
          </button>
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-ink dark:text-night-ink">
          Solo Meetups
        </h1>
        <p className="text-sm text-muted dark:text-night-muted">
          Add city date windows to check anonymized solo traveler overlap — never hotels or live GPS.
        </p>
      </header>

      {error && (
        <div className="rounded-2xl bg-terracotta-soft dark:bg-terracotta/20 border border-terracotta/30 px-4 py-3 text-xs text-terracotta dark:text-terracotta-bright flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div className="rounded-2xl bg-tealfold/10 dark:bg-tealfold-bright/15 border border-tealfold/20 px-4 py-3 text-xs text-tealfold dark:text-tealfold-bright flex items-start gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{notice}</span>
        </div>
      )}

      {/* Top Status Bar & Quick Profile Editor */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold ${
                isMatchingActive
                  ? 'bg-tealfold/15 text-tealfold dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                  : 'bg-paper dark:bg-night text-muted dark:text-night-muted border border-stoneLine dark:border-night-border'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  isMatchingActive ? 'bg-tealfold dark:bg-tealfold-bright' : 'bg-muted'
                }`}
              />
              {isMatchingActive ? 'Active' : 'Paused'}
            </span>
            <p className="text-xs text-muted dark:text-night-muted">
              {isMatchingActive
                ? 'Included in anonymized overlap counts for your windows.'
                : 'Hidden from overlap counts until you resume.'}
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={toggleBusy}
              onClick={() => void handleToggleMatching()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-3.5 py-2 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[38px]"
            >
              {isMatchingActive ? (
                <>
                  <PauseCircle className="w-4 h-4 text-amberfold" />
                  Pause Matching
                </>
              ) : (
                <>
                  <PlayCircle className="w-4 h-4 text-tealfold dark:text-tealfold-bright" />
                  Resume Matching
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setProfileEditorOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-3.5 py-2 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[38px]"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {profileEditorOpen ? 'Close Profile' : 'Edit Profile'}
            </button>
          </div>
        </div>

        {profileEditorOpen && (
          <form
            onSubmit={handleSaveProfileDetails}
            className="pt-4 border-t border-stoneLine dark:border-night-border space-y-3"
          >
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs font-semibold text-ink dark:text-night-ink">
                  Short bio (shown only when you join a hangout)
                </label>
                <span className="text-[11px] text-muted">{bioInput.length}/240</span>
              </div>
              <textarea
                rows={2}
                maxLength={240}
                value={bioInput}
                onChange={(e) => setBioInput(e.target.value)}
                placeholder="e.g., Coffee walks, contemporary art museums, and street food."
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Languages (comma-separated, max 8)
                </label>
                <input
                  type="text"
                  value={languagesInput}
                  onChange={(e) => setLanguagesInput(e.target.value)}
                  placeholder="English, Japanese, French"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm min-h-[40px]"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Travel style tags (comma-separated, max 8)
                </label>
                <input
                  type="text"
                  value={tagsInput}
                  onChange={(e) => setTagsInput(e.target.value)}
                  placeholder="coffee, museums, photography"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm min-h-[40px]"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Direct message preference
              </label>
              <select
                value={dmPrefInput}
                onChange={(e) => setDmPrefInput(e.target.value as DMPreference)}
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2 text-sm min-h-[40px]"
              >
                <option value="after_shared_hangout">
                  Only after a shared public hangout (Recommended)
                </option>
                <option value="mutual_opt_in">Mutual opt-in only</option>
                <option value="disabled">Disabled (public hangouts only)</option>
              </select>
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setProfileEditorOpen(false)}
                className="rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-4 py-2 text-xs font-semibold"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={profileSaving}
                className="rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-semibold px-4 py-2 text-xs"
              >
                {profileSaving ? 'Saving…' : 'Save Solo Profile'}
              </button>
            </div>
          </form>
        )}
      </section>

      {/* Add Travel Window Card */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-ink dark:text-night-ink">
              Add Travel Window
            </h2>
            <p className="text-xs text-muted dark:text-night-muted">
              Check anonymized date overlap in one of our 5 supported cities.
            </p>
          </div>
        </div>

        {upcomingTrips.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[11px] font-bold uppercase tracking-wider text-muted dark:text-night-muted">
              One-tap prefill from your upcoming trips
            </p>
            <div className="flex flex-wrap gap-2">
              {upcomingTrips.map((trip) => (
                <button
                  key={trip.id}
                  type="button"
                  onClick={() => void handlePrefillFromTrip(trip)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-tealfold/30 bg-tealfold/5 dark:bg-tealfold-bright/10 hover:border-tealfold px-3 py-1.5 text-xs font-semibold text-tealfold dark:text-tealfold-bright transition"
                >
                  <Sparkles className="w-3 h-3" />
                  <span>{trip.title}</span>
                  <span className="text-[11px] opacity-75">
                    ({trip.start_date.slice(5)}–{trip.end_date.slice(5)})
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}

        <form onSubmit={handleAddWindow} className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                City
              </label>
              <select
                value={selectedCitySlug}
                onChange={(e) => {
                  setSelectedCitySlug(e.target.value);
                  setLinkedTripId(null);
                }}
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[42px]"
              >
                {destinations.map((dest) => (
                  <option key={dest.slug} value={dest.slug}>
                    {dest.name} ({dest.country_code})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Arrival date
              </label>
              <input
                type="date"
                required
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[42px]"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Departure date
              </label>
              <input
                type="date"
                required
                min={startDate}
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2.5 text-sm min-h-[42px]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="inline-flex items-center gap-2 rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border px-3 py-2 text-xs text-muted dark:text-night-muted">
              <EyeOff className="w-3.5 h-3.5 text-tealfold dark:text-tealfold-bright shrink-0" />
              <span>
                Only your city and date window are used — never your hotel or live location.
              </span>
            </div>

            <button
              type="submit"
              disabled={windowBusy || !isMatchingActive}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-bold px-4 py-2.5 text-xs transition min-h-[42px]"
            >
              <Plus className="w-4 h-4" />
              {windowBusy ? 'Adding…' : 'Join City Window'}
            </button>
          </div>
          {!isMatchingActive && (
            <p className="text-xs text-amberfold font-medium">
              Resume Solo Matching above to add a new travel window.
            </p>
          )}
        </form>
      </section>

      {/* My Overlap Windows List */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-ink dark:text-night-ink">
            My Overlap Windows
          </h2>
          <span className="text-xs text-muted dark:text-night-muted">
            {windows.length} {windows.length === 1 ? 'window' : 'windows'}
          </span>
        </div>

        {windows.length === 0 ? (
          <div className="rounded-xl border border-dashed border-stoneLine dark:border-night-border p-5 text-center space-y-1">
            <p className="text-sm font-semibold text-ink dark:text-night-ink">
              No travel windows yet
            </p>
            <p className="text-xs text-muted dark:text-night-muted">
              Add a city and date range above to join the double-blind waitlist.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {windows.map((win) => {
              const met = win.overlap_state === 'threshold_met';
              return (
                <div
                  key={win.id}
                  className="rounded-xl border border-stoneLine dark:border-night-border bg-paper/60 dark:bg-night/50 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                >
                  <div className="space-y-1.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedCitySlug(win.destination_slug)}
                        className="text-sm font-bold text-ink dark:text-night-ink hover:text-tealfold dark:hover:text-tealfold-bright transition"
                      >
                        {win.destination_name}
                      </button>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                          win.is_solo_enabled
                            ? 'bg-tealfold/15 text-tealfold dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                            : 'bg-amberfold/15 text-amberfold'
                        }`}
                      >
                        {win.is_solo_enabled ? 'Active City' : 'Waitlist Mode'}
                      </span>
                    </div>

                    <p className="text-xs text-muted dark:text-night-muted flex items-center gap-1.5">
                      <CalendarRange className="w-3.5 h-3.5 shrink-0" />
                      <span>{formatDateRange(win.start_date, win.end_date)}</span>
                    </p>

                    <div
                      className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold ${
                        met
                          ? 'bg-tealfold/15 text-tealfold dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                          : 'bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border text-muted dark:text-night-muted'
                      }`}
                    >
                      <Users className="w-3.5 h-3.5 shrink-0" />
                      <span>{win.display_label}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => void handleDeleteWindow(win.id)}
                    aria-label={`Remove ${win.destination_name} travel window`}
                    className="self-start sm:self-center inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-surface dark:bg-night-surface hover:border-terracotta hover:text-terracotta px-3 py-2 text-xs font-semibold text-muted transition min-h-[38px]"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Remove
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* City Hangouts / Waitlist Progress Section */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-ink dark:text-night-ink">
              Public Hangouts · {selectedDestination?.name || 'Selected City'}
            </h2>
            <p className="text-xs text-muted dark:text-night-muted">
              Small-group meetups (2–10 people) hosted strictly in public venues.
            </p>
          </div>

          {hangoutsEnabled && isMatchingActive && (
            <button
              type="button"
              onClick={() => setCreateHangoutOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-3.5 py-2 text-xs transition min-h-[38px]"
            >
              <Plus className="w-4 h-4" />
              Create Hangout
            </button>
          )}
        </div>

        {!isMatchingActive ? (
          <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 text-xs text-muted dark:text-night-muted">
            Resume Solo Matching to browse or join public hangouts.
          </div>
        ) : hangoutsLoading ? (
          <p className="text-xs text-muted dark:text-night-muted py-2">
            Checking {selectedDestination?.name} hangouts…
          </p>
        ) : !hangoutsEnabled ? (
          <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 space-y-2">
            <div className="flex items-center gap-2 text-xs font-bold text-amberfold">
              <Clock className="w-4 h-4" />
              {selectedDestination?.name} is currently in Waitlist Mode
            </div>
            <p className="text-xs text-muted dark:text-night-muted leading-relaxed">
              Public hangouts unlock city-by-city only once enough opted-in solo travelers overlap in the same date window — preventing empty feeds and protecting traveler privacy. Add your travel window above so we can notify you as soon as {selectedDestination?.name} opens.
            </p>
          </div>
        ) : hangouts.length === 0 ? (
          <div className="rounded-xl border border-dashed border-stoneLine dark:border-night-border p-5 text-center space-y-1">
            <p className="text-sm font-semibold text-ink dark:text-night-ink">
              No upcoming hangouts in {selectedDestination?.name} yet
            </p>
            <p className="text-xs text-muted dark:text-night-muted">
              Host a casual coffee or museum lobby meetup for 2–10 travelers.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {hangouts.map((h) => (
              <div
                key={h.id}
                className="rounded-xl border border-stoneLine dark:border-night-border bg-paper/60 dark:bg-night/50 p-4 space-y-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase bg-tealfold/10 text-tealfold dark:text-tealfold-bright">
                        {h.category}
                      </span>
                      <h3 className="text-sm font-bold text-ink dark:text-night-ink">
                        {h.title}
                      </h3>
                    </div>
                    <p className="text-xs text-muted dark:text-night-muted flex items-center gap-1.5">
                      <MapPin className="w-3.5 h-3.5 shrink-0 text-tealfold dark:text-tealfold-bright" />
                      <span>
                        {h.public_venue_name} · {h.meeting_area_label}
                      </span>
                    </p>
                    <p className="text-xs text-muted dark:text-night-muted flex items-center gap-1.5">
                      <Clock className="w-3.5 h-3.5 shrink-0" />
                      <span>{formatHangoutTime(h.starts_at, h.ends_at)}</span>
                    </p>
                  </div>

                  {/* Report / Block menu */}
                  {!h.is_host && (
                    <div className="relative">
                      <button
                        type="button"
                        onClick={() =>
                          setOpenMenuHangoutId((prev) => (prev === h.id ? null : h.id))
                        }
                        aria-label="Hangout safety options"
                        className="p-1.5 rounded-lg text-muted hover:text-ink dark:hover:text-night-ink hover:bg-surface dark:hover:bg-night-surface"
                      >
                        <MoreVertical className="w-4 h-4" />
                      </button>
                      {openMenuHangoutId === h.id && (
                        <div className="absolute right-0 mt-1 w-44 rounded-xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet py-1 z-20">
                          <button
                            type="button"
                            onClick={() => {
                              setOpenMenuHangoutId(null);
                              openSafetyControls('report', {
                                targetType: 'hangout',
                                targetId: h.id,
                                reportedUserId: h.creator_user_id || undefined,
                                targetLabel: `hangout "${h.title}"`,
                              });
                            }}
                            className="w-full px-3 py-2 text-left text-xs font-semibold text-ink dark:text-night-ink hover:bg-paper dark:hover:bg-night flex items-center gap-2"
                          >
                            <Flag className="w-3.5 h-3.5 text-terracotta" />
                            Report hangout
                          </button>
                          {h.creator_user_id && (
                            <button
                              type="button"
                              onClick={() => void handleBlockHost(h)}
                              className="w-full px-3 py-2 text-left text-xs font-semibold text-terracotta hover:bg-paper dark:hover:bg-night flex items-center gap-2"
                            >
                              <Ban className="w-3.5 h-3.5" />
                              Block host
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {h.description && (
                  <p className="text-xs text-muted dark:text-night-muted leading-relaxed">
                    {h.description}
                  </p>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <span className="text-xs font-semibold text-muted dark:text-night-muted">
                    Hosted by {h.host_display_name} · {h.attendee_count}/{h.max_attendees}{' '}
                    spots
                  </span>

                  <button
                    type="button"
                    disabled={!h.is_joined && h.attendee_count >= h.max_attendees}
                    onClick={() => void handleJoinLeaveHangout(h)}
                    className={`rounded-xl px-3.5 py-2 text-xs font-semibold transition min-h-[36px] ${
                      h.is_joined
                        ? 'border border-stoneLine dark:border-night-border bg-surface dark:bg-night-surface hover:border-terracotta text-ink dark:text-night-ink'
                        : 'bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white'
                    }`}
                  >
                    {h.is_joined
                      ? 'Leave'
                      : h.attendee_count >= h.max_attendees
                        ? 'Full'
                        : 'Join Hangout'}
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Create Hangout Modal (Active cities only) */}
      {createHangoutOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/60 backdrop-blur-xs p-0 md:p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-hangout-title"
        >
          <form
            onSubmit={handleCreateHangout}
            className="w-full md:max-w-md max-h-[90vh] overflow-y-auto rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] space-y-3.5"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2
                  id="create-hangout-title"
                  className="text-base font-bold text-ink dark:text-night-ink"
                >
                  Create Public Hangout in {selectedDestination?.name}
                </h2>
                <p className="text-xs text-muted dark:text-night-muted">
                  Public cafes, museum lobbies, or parks only (2–10 attendees).
                </p>
              </div>
              <button
                type="button"
                onClick={() => setCreateHangoutOpen(false)}
                aria-label="Close"
                className="p-1.5 rounded-lg text-muted hover:text-ink dark:hover:text-night-ink"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Title
              </label>
              <input
                type="text"
                required
                minLength={3}
                maxLength={100}
                value={hangoutTitle}
                onChange={(e) => setHangoutTitle(e.target.value)}
                placeholder="Morning pour-over & museum walk"
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm min-h-[40px]"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Category
                </label>
                <select
                  value={hangoutCategory}
                  onChange={(e) => setHangoutCategory(e.target.value as HangoutCategory)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2 text-sm min-h-[40px]"
                >
                  {HANGOUT_CATEGORIES.map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Max attendees (2–10)
                </label>
                <input
                  type="number"
                  min={2}
                  max={10}
                  required
                  value={hangoutMax}
                  onChange={(e) => setHangoutMax(Math.min(10, Math.max(2, Number(e.target.value))))}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3 py-2 text-sm min-h-[40px]"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Public venue name
              </label>
              <input
                type="text"
                required
                minLength={2}
                maxLength={200}
                value={hangoutVenue}
                onChange={(e) => setHangoutVenue(e.target.value)}
                placeholder="e.g., Blue Bottle Coffee Kiyosumi"
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm min-h-[40px]"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Neighborhood / meeting area
              </label>
              <input
                type="text"
                required
                minLength={2}
                maxLength={200}
                value={hangoutArea}
                onChange={(e) => setHangoutArea(e.target.value)}
                placeholder="e.g., Koto Ward"
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm min-h-[40px]"
              />
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Date
                </label>
                <input
                  type="date"
                  required
                  value={hangoutDate}
                  onChange={(e) => setHangoutDate(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-2.5 py-2 text-xs min-h-[40px]"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Start
                </label>
                <input
                  type="time"
                  required
                  value={hangoutStartTime}
                  onChange={(e) => setHangoutStartTime(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-2.5 py-2 text-xs min-h-[40px]"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  End
                </label>
                <input
                  type="time"
                  required
                  value={hangoutEndTime}
                  onChange={(e) => setHangoutEndTime(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-2.5 py-2 text-xs min-h-[40px]"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Notes (optional)
              </label>
              <textarea
                rows={2}
                maxLength={500}
                value={hangoutDesc}
                onChange={(e) => setHangoutDesc(e.target.value)}
                placeholder="Anything helpful to know before meeting up."
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2 text-sm"
              />
            </div>

            <div className="flex gap-2.5 pt-1">
              <button
                type="submit"
                disabled={hangoutSubmitting}
                className="flex-1 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-50 text-white font-bold py-2.5 px-4 text-sm min-h-[44px]"
              >
                {hangoutSubmitting ? 'Creating…' : 'Publish Hangout'}
              </button>
              <button
                type="button"
                onClick={() => setCreateHangoutOpen(false)}
                className="rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-4 py-2.5 text-sm font-semibold min-h-[44px]"
              >
                Cancel
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Safety Controls Bottom Sheet / Modal */}
      <SafetyControlsSheet
        open={safetySheetOpen}
        onClose={() => {
          setSafetySheetOpen(false);
          setReportPreset(null);
        }}
        currentUserId={user!.id}
        initialTab={safetyInitialTab}
        reportPreset={reportPreset}
        onSafetyChanged={() => void refreshAfterSafetyChange()}
      />
    </div>
  );
};
