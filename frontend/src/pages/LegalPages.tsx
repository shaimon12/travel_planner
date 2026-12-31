import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';

const LegalShell: React.FC<{
  title: string;
  updated: string;
  children: React.ReactNode;
}> = ({ title, updated, children }) => (
  <div className="min-h-dvh bg-paper dark:bg-night text-ink dark:text-night-ink px-4 py-8 sm:py-10">
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="flex items-center justify-between gap-3">
        <Link
          to="/settings"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Settings
        </Link>
        <Link to="/plan" className="flex items-center gap-2">
          <img
            src="/icons/favicon.svg"
            alt="Dayfold"
            className="w-6 h-6 rounded-md"
          />
          <span className="text-sm font-bold">Dayfold</span>
        </Link>
      </div>

      <article className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-6 sm:p-8 space-y-6">
        <header className="space-y-1 border-b border-stoneLine dark:border-night-border pb-4">
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight">
            {title}
          </h1>
          <p className="text-xs text-muted dark:text-night-muted">
            Version 2026-04 · Last updated {updated} · Governing entity &amp; jurisdiction: Draft pending store launch
          </p>
        </header>

        <div className="space-y-5 text-sm leading-relaxed text-ink/90 dark:text-night-ink/90">
          {children}
        </div>
      </article>
    </div>
  </div>
);

export const PrivacyPage: React.FC = () => (
  <LegalShell title="Privacy Policy" updated="April 2026">
    <section className="space-y-2">
      <h2 className="text-base font-bold">1. What Dayfold collects</h2>
      <p>
        You can plan and view itineraries in Dayfold without creating an account. When you plan as a guest, your trip snapshot is cached locally on your device using browser IndexedDB storage so it works offline.
      </p>
      <p>
        If you create an optional account, we store your email address, display name, hashed password, and the trips and checklists you choose to sync.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">2. What Dayfold does NOT collect or share</h2>
      <ul className="list-disc pl-5 space-y-1 text-muted dark:text-night-muted">
        <li>We do not send your trip plans, notes, or personal data to third-party language models or ad networks.</li>
        <li>We do not collect background or live GPS location tracking.</li>
        <li>We do not require or store hotel street addresses or passport numbers.</li>
        <li>Public share links are strictly opt-in (off by default) and strip all private notes, email addresses, and account identifiers.</li>
      </ul>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">3. Offline storage on your device</h2>
      <p>
        Dayfold uses browser IndexedDB and a Progressive Web App cache to store your selected itineraries and city catalogs locally. You can clear all local offline data anytime from Settings → Offline Storage.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">4. Account deletion &amp; audit-hash retention</h2>
      <p>
        You can permanently delete your account anytime inside Settings or via our public web form at{' '}
        <Link
          to="/delete-account"
          className="font-semibold text-tealfold dark:text-tealfold-bright underline"
        >
          /delete-account
        </Link>
        . Deletion immediately removes your profile, email, sign-in identities, trips, checklists, and push tokens.
      </p>
      <p>
        To maintain legal and safety compliance, Dayfold detaches your user ID (setting it to null) and retains only a one-way salted HMAC-SHA256 audit hash on consent records, account deletion logs, and moderation actions, and scrubs any user-authored meetup messages to <code>[deleted]</code>.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">5. Contact</h2>
      <p>
        For privacy questions or data requests, email{' '}
        <a
          href="mailto:support@travel-planner-ai.com"
          className="font-semibold text-tealfold dark:text-tealfold-bright underline"
        >
          support@travel-planner-ai.com
        </a>
        .
      </p>
    </section>
  </LegalShell>
);

export const TermsPage: React.FC = () => (
  <LegalShell title="Terms of Service" updated="April 2026">
    <section className="space-y-2">
      <h2 className="text-base font-bold">1. Using Dayfold</h2>
      <p>
        Dayfold provides deterministic itinerary grouping, walking/transit time estimates, and weather-aware day scheduling for personal travel planning. Opening hours, local transit conditions, and forecasts can change without notice — please verify critical bookings and venue hours before traveling.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">2. Accounts &amp; shared itineraries</h2>
      <p>
        You are responsible for keeping your account credentials secure. When you enable a public share link on a trip, anyone with that URL may view the non-private stop schedule and remix it for their own travel dates. You can revoke public sharing at any time from the trip Share menu.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">3. Acceptable use</h2>
      <p>
        You agree not to abuse rate limits, scrape the service, attempt unauthorized access to other travelers&apos; trips, or violate our{' '}
        <Link
          to="/safety"
          className="font-semibold text-tealfold dark:text-tealfold-bright underline"
        >
          Safety &amp; Community Guidelines
        </Link>
        .
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">4. Disclaimer &amp; governing terms</h2>
      <p>
        Dayfold is provided &ldquo;as is&rdquo; without warranties of uninterrupted availability or travel outcome guarantees. Governing entity and jurisdiction details: Draft pending store launch. Questions may be sent to{' '}
        <a
          href="mailto:support@travel-planner-ai.com"
          className="font-semibold text-tealfold dark:text-tealfold-bright underline"
        >
          support@travel-planner-ai.com
        </a>
        .
      </p>
    </section>
  </LegalShell>
);

export const SafetyPage: React.FC = () => (
  <LegalShell title="Safety & Community Guidelines" updated="April 2026">
    <section className="space-y-2">
      <h2 className="text-base font-bold">1. Adults 18+ only for Solo Meetups</h2>
      <p>
        Dayfold Solo Meetups is strictly restricted to travelers aged 18 and older. Participation is opt-in (off by default) and requires explicit age attestation and agreement to these guidelines before accessing any community feature.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">2. Zero tolerance for CSAE and exploitation</h2>
      <p>
        Dayfold maintains a strict zero-tolerance policy against Child Sexual Abuse and Exploitation (CSAE), grooming, trafficking, harassment, hate speech, doxxing, and unsafe meetup solicitation. Suspected CSAE or underage risk triggers immediate account suspension, evidence preservation, and escalation to relevant authorities.
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">3. Public venues &amp; privacy safeguards</h2>
      <ul className="list-disc pl-5 space-y-1 text-muted dark:text-night-muted">
        <li>Meetups are limited to small groups in public venues (cafes, museums, parks, public squares).</li>
        <li>Never share hotel room numbers, accommodation addresses, or live real-time location pins.</li>
        <li>Direct messages are locked by default and only unlock after mutual opt-in via a shared public hangout.</li>
        <li>Instant user blocking, keyword muting, and in-app abuse reporting are built into the social layer.</li>
      </ul>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">4. Reporting a safety concern</h2>
      <p>
        If you witness or experience unsafe conduct, email our trust &amp; safety desk immediately at{' '}
        <a
          href="mailto:support@travel-planner-ai.com"
          className="font-semibold text-tealfold dark:text-tealfold-bright underline"
        >
          support@travel-planner-ai.com
        </a>
        . If you are in immediate physical danger, contact local emergency services first.
      </p>
    </section>
  </LegalShell>
);

export const AttributionsPage: React.FC = () => (
  <LegalShell title="Data Attributions & Open Licenses" updated="April 2026">
    <section className="space-y-2">
      <h2 className="text-base font-bold">OpenStreetMap (ODbL)</h2>
      <p>
        Point-of-interest names, coordinates, categories, and neighborhood metadata are derived from OpenStreetMap data.
      </p>
      <p className="text-xs text-muted dark:text-night-muted">
        © OpenStreetMap contributors — available under the Open Database License (ODbL 1.0):{' '}
        <a
          href="https://www.openstreetmap.org/copyright"
          target="_blank"
          rel="noopener noreferrer"
          className="text-tealfold dark:text-tealfold-bright underline"
        >
          openstreetmap.org/copyright
        </a>
        .
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">OpenFreeMap &amp; OpenMapTiles</h2>
      <p>
        Interactive vector street maps and light/dark basemap styles are provided by OpenFreeMap using the OpenMapTiles schema and rendered with MapLibre GL JS (BSD-3-Clause).
      </p>
      <p className="text-xs text-muted dark:text-night-muted">
        Vector map tiles by{' '}
        <a
          href="https://openfreemap.org"
          target="_blank"
          rel="noopener noreferrer"
          className="text-tealfold dark:text-tealfold-bright underline"
        >
          OpenFreeMap
        </a>{' '}
        · ©{' '}
        <a
          href="https://www.openmaptiles.org/"
          target="_blank"
          rel="noopener noreferrer"
          className="text-tealfold dark:text-tealfold-bright underline"
        >
          OpenMapTiles
        </a>{' '}
        (based on OpenStreetMap data).
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">Open-Meteo (CC BY 4.0)</h2>
      <p>
        Daily weather forecasts used for rain/heat alerts and weather-smart day swaps are provided by Open-Meteo.
      </p>
      <p className="text-xs text-muted dark:text-night-muted">
        Weather data by Open-Meteo.com — licensed under Creative Commons Attribution 4.0 International (CC BY 4.0):{' '}
        <a
          href="https://open-meteo.com/en/terms"
          target="_blank"
          rel="noopener noreferrer"
          className="text-tealfold dark:text-tealfold-bright underline"
        >
          open-meteo.com/en/terms
        </a>
        .
      </p>
    </section>

    <section className="space-y-2">
      <h2 className="text-base font-bold">Icons &amp; External Map Links</h2>
      <p>
        Interface icons are powered by Lucide (ISC License). Turn-by-turn navigation deep links open Google Maps externally when tapped by the user.
      </p>
    </section>
  </LegalShell>
);
