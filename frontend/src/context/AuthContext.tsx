import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  GUEST_TRIPS_STORAGE_KEY,
  TOKEN_STORAGE_KEY,
  USER_STORAGE_KEY,
  fetchCurrentUser,
  loginUser,
  onUnauthorized,
  registerUser,
} from '../services/api';
import type { UserResponse } from '../types';

interface AuthContextValue {
  user: UserResponse | null;
  token: string | null;
  isLoading: boolean;
  guestTripIds: string[];
  addGuestTripId: (tripId: string) => void;
  removeGuestTripId: (tripId: string) => void;
  login: (email: string, password: string) => Promise<UserResponse>;
  register: (params: {
    email: string;
    password: string;
    displayName?: string;
    acceptedPolicies?: boolean;
    guestTripId?: string | null;
  }) => Promise<UserResponse>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

function readStoredUser(): UserResponse | null {
  try {
    const raw = localStorage.getItem(USER_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as UserResponse) : null;
  } catch {
    return null;
  }
}

function readGuestTripIds(): string[] {
  try {
    const raw = localStorage.getItem(GUEST_TRIPS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((id) => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() =>
    localStorage.getItem(TOKEN_STORAGE_KEY)
  );
  const [user, setUser] = useState<UserResponse | null>(readStoredUser);
  const [isLoading, setIsLoading] = useState<boolean>(Boolean(token));
  const [guestTripIds, setGuestTripIds] = useState<string[]>(readGuestTripIds);

  const persistGuestIds = useCallback((ids: string[]) => {
    setGuestTripIds(ids);
    try {
      localStorage.setItem(GUEST_TRIPS_STORAGE_KEY, JSON.stringify(ids));
    } catch {
      // Ignore storage errors
    }
  }, []);

  const addGuestTripId = useCallback(
    (tripId: string) => {
      setGuestTripIds((prev) => {
        const next = [tripId, ...prev.filter((id) => id !== tripId)].slice(0, 30);
        try {
          localStorage.setItem(GUEST_TRIPS_STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore
        }
        return next;
      });
    },
    []
  );

  const removeGuestTripId = useCallback((tripId: string) => {
    setGuestTripIds((prev) => {
      const next = prev.filter((id) => id !== tripId);
      try {
        localStorage.setItem(GUEST_TRIPS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore
      }
      return next;
    });
  }, []);

  const logout = useCallback(() => {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
    localStorage.removeItem(USER_STORAGE_KEY);
    setToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    return onUnauthorized(() => {
      setToken(null);
      setUser(null);
    });
  }, []);

  useEffect(() => {
    if (!token) {
      setIsLoading(false);
      return;
    }
    let cancelled = false;
    fetchCurrentUser()
      .then((me) => {
        if (cancelled) return;
        setUser(me);
        localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(me));
      })
      .catch(() => {
        // Keep cached user if offline; 401 interceptor already clears session if expired
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [token]);

  const login = async (email: string, password: string): Promise<UserResponse> => {
    const res = await loginUser({ email, password });
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(res.user));
    setToken(res.access_token);
    setUser(res.user);
    return res.user;
  };

  const register = async (params: {
    email: string;
    password: string;
    displayName?: string;
    acceptedPolicies?: boolean;
    guestTripId?: string | null;
  }): Promise<UserResponse> => {
    const targetGuestTripId = params.guestTripId ?? guestTripIds[0] ?? null;
    const res = await registerUser({
      email: params.email,
      password: params.password,
      display_name: params.displayName,
      guest_trip_id: targetGuestTripId,
      accepted_policies: params.acceptedPolicies,
      policy_version: '2026-04',
      source_platform: 'web',
    });
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(res.user));
    setToken(res.access_token);
    setUser(res.user);
    if (targetGuestTripId) {
      persistGuestIds(guestTripIds.filter((id) => id !== targetGuestTripId));
    }
    return res.user;
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isLoading,
        guestTripIds,
        addGuestTripId,
        removeGuestTripId,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used within an AuthProvider');
  return ctx;
}
