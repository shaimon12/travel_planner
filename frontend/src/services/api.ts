import axios from 'axios';
import {
  TripSession,
  TripDetail,
  TripCreateInput,
  ChatResponsePayload,
  DestinationAnalytics,
  User,
  AuthResponse,
} from '../types';

function resolveApiBaseUrl(): string {
  const rawEnvUrl = (import.meta.env.VITE_API_URL || '').trim();
  if (!rawEnvUrl) {
    return import.meta.env.DEV ? 'http://localhost:8000/api' : '/api';
  }

  // Strip any trailing slashes so URL joins never produce double slashes (e.g. //api/trips)
  const normalized = rawEnvUrl.replace(/\/+$/, '');
  return normalized.endsWith('/api') ? normalized : `${normalized}/api`;
}

const API_BASE_URL = resolveApiBaseUrl();

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 90000, // accommodate multi-agent LLM reasoning and automatic retries
});

/**
 * Extracts a human-readable error message from a FastAPI/Axios error payload.
 * Prefers backend JSON `detail` (e.g. 502 or 429) over generic connection fallbacks.
 */
export function extractApiErrorMessage(error: unknown, fallback: string): string {
  if (axios.isAxiosError(error)) {
    const data = error.response?.data as
      | { detail?: unknown; message?: unknown; error?: unknown }
      | string
      | undefined;

    if (data && typeof data === 'object') {
      if (typeof data.detail === 'string' && data.detail.trim()) {
        return data.detail.trim();
      }
      if (Array.isArray(data.detail) && data.detail.length > 0) {
        const joined = data.detail
          .map((item: unknown) => {
            if (typeof item === 'string') return item;
            if (item && typeof item === 'object' && 'msg' in item) {
              return String((item as { msg?: unknown }).msg || '');
            }
            return '';
          })
          .filter(Boolean)
          .join('; ');
        if (joined) return joined;
      }
      if (typeof data.message === 'string' && data.message.trim()) {
        return data.message.trim();
      }
    } else if (typeof data === 'string' && data.trim()) {
      try {
        const parsed = JSON.parse(data);
        if (typeof parsed?.detail === 'string' && parsed.detail.trim()) {
          return parsed.detail.trim();
        }
      } catch {
        const trimmed = data.trim();
        if (!trimmed.startsWith('<') && trimmed.length <= 300) {
          return trimmed;
        }
      }
    }

    if (error.code === 'ECONNABORTED') {
      return 'Request timed out while waiting for the AI provider. Please try again.';
    }
    if (error.response?.status === 429) {
      return 'Rate limit exceeded. Please wait a moment before trying again.';
    }
    if (error.response?.status === 502) {
      return 'The AI provider returned an invalid or empty response. Please try again.';
    }
  } else if (error instanceof Error && error.message.trim()) {
    return error.message.trim();
  }

  return fallback;
}

// Axios Request Interceptor: Attach JWT Bearer Token & BYOK Custom Headers
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('travel_planner_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }

    // BYOK (Bring Your Own Key) Custom LLM Overrides
    const customApiKey = localStorage.getItem('customApiKey');
    const customBaseUrl = localStorage.getItem('customBaseUrl');
    const customModel = localStorage.getItem('customModel');

    if (customApiKey && customApiKey.trim()) {
      config.headers['X-API-Key'] = customApiKey.trim();
    }
    if (customBaseUrl && customBaseUrl.trim()) {
      config.headers['X-Base-URL'] = customBaseUrl.trim();
    }
    if (customModel && customModel.trim()) {
      config.headers['X-Model-Name'] = customModel.trim();
    }

    return config;
  },
  (error) => Promise.reject(error)
);

// Axios Response Interceptor: Handle Unauthorized & Surface Backend Detail Messages
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      // Don't clear on login/register attempt failures
      if (!error.config?.url?.includes('/auth/login') && !error.config?.url?.includes('/auth/register')) {
        localStorage.removeItem('travel_planner_token');
        localStorage.removeItem('travel_planner_user');
        window.dispatchEvent(new Event('auth-unauthorized'));
      }
    }

    const detail = error.response?.data?.detail;
    if (typeof detail === 'string' && detail.trim()) {
      error.message = detail.trim();
    }

    return Promise.reject(error);
  }
);

export const apiService = {
  // ================= Auth Endpoints =================
  /**
   * Registers a new tenant user.
   */
  async register(data: { email: string; password: string; name?: string; guest_trip_id?: string }): Promise<AuthResponse> {
    const response = await apiClient.post<AuthResponse>('/auth/register', data);
    return response.data;
  },

  /**
   * Authenticates user and returns JWT token.
   */
  async login(data: { email: string; password: string }): Promise<AuthResponse> {
    const response = await apiClient.post<AuthResponse>('/auth/login', data);
    return response.data;
  },

  /**
   * Fetches current authenticated user profile.
   */
  async getMe(): Promise<User> {
    const response = await apiClient.get<User>('/auth/me');
    return response.data;
  },

  // ================= Trip Endpoints =================
  /**
   * Fetches list of all trip planning sessions for the authenticated user.
   */
  async fetchTrips(): Promise<TripSession[]> {
    const response = await apiClient.get<TripSession[]>('/trips');
    return response.data;
  },

  /**
   * Fetches single trip session details including full chat history and destination analytics.
   */
  async getTrip(tripId: string): Promise<TripDetail> {
    const response = await apiClient.get<TripDetail>(`/trips/${tripId}`);
    return response.data;
  },

  /**
   * Creates new trip session, triggering LangGraph 3-node agent workflow.
   */
  async createTrip(data: TripCreateInput): Promise<TripDetail> {
    const response = await apiClient.post<TripDetail>('/trips', data);
    return response.data;
  },

  /**
   * Sends user follow-up query to LangGraph conversational agent.
   */
  async sendMessage(tripId: string, message: string): Promise<ChatResponsePayload> {
    const response = await apiClient.post<ChatResponsePayload>(`/trips/${tripId}/chat`, {
      message,
    });
    return response.data;
  },

  /**
   * Deletes a trip session and cascades removal of chat history and analytics.
   */
  async deleteTrip(tripId: string): Promise<void> {
    await apiClient.delete(`/trips/${tripId}`);
  },

  /**
   * Fetches latest tourism analytics for a trip destination.
   */
  async getAnalytics(tripId: string): Promise<DestinationAnalytics> {
    const response = await apiClient.get<DestinationAnalytics>(`/trips/${tripId}/analytics`);
    return response.data;
  },
};
