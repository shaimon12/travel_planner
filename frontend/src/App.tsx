import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { AuthProvider } from './context/AuthContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { AppShell } from './components/AppShell';
import { PlanPage } from './pages/PlanPage';
import { TripsPage } from './pages/TripsPage';
import { TripWorkspacePage } from './pages/TripWorkspacePage';
import { SharePage } from './pages/SharePage';
import { MeetupsPage } from './pages/MeetupsPage';
import { SettingsPage } from './pages/SettingsPage';
import { AuthPage } from './pages/AuthPage';
import { DeleteAccountPage } from './pages/DeleteAccountPage';
import {
  AttributionsPage,
  PrivacyPage,
  SafetyPage,
  TermsPage,
} from './pages/LegalPages';

export const App: React.FC = () => {
  return (
    <ErrorBoundary>
      <ThemeProvider>
        <AuthProvider>
          <BrowserRouter>
            <Routes>
              {/* Main App Shell with bottom tab bar / desktop navigation rail */}
              <Route element={<AppShell />}>
                <Route path="/" element={<PlanPage />} />
                <Route path="/plan" element={<PlanPage />} />
                <Route path="/trips" element={<TripsPage />} />
                <Route path="/trips/:id" element={<TripWorkspacePage />} />
                <Route path="/meetups" element={<MeetupsPage />} />
                <Route path="/settings" element={<SettingsPage />} />
              </Route>

              {/* Standalone routes (public share, auth, compliance, legal) */}
              <Route path="/s/:slug" element={<SharePage />} />
              <Route path="/auth" element={<AuthPage />} />
              <Route path="/delete-account" element={<DeleteAccountPage />} />
              <Route path="/privacy" element={<PrivacyPage />} />
              <Route path="/terms" element={<TermsPage />} />
              <Route path="/safety" element={<SafetyPage />} />
              <Route path="/attributions" element={<AttributionsPage />} />

              {/* Catch-all redirects cleanly to /plan */}
              <Route path="*" element={<Navigate to="/plan" replace />} />
            </Routes>
          </BrowserRouter>
        </AuthProvider>
      </ThemeProvider>
    </ErrorBoundary>
  );
};

export default App;
