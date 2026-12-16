/** Runtime configuration: API base URL and optional bearer token (both overridable in Settings). */

const URL_KEY = "usde.apiUrl";
const TOKEN_KEY = "usde.apiToken";
export const SETTINGS_EVENT = "usde-settings-changed";

export const DEFAULT_API_URL = (process.env.NEXT_PUBLIC_USDE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function getApiUrl(): string {
  const v = storage()?.getItem(URL_KEY);
  return (v && v.trim() ? v.trim() : DEFAULT_API_URL).replace(/\/+$/, "");
}

export function getApiUrlOverride(): string {
  return storage()?.getItem(URL_KEY) ?? "";
}

export function getToken(): string {
  return storage()?.getItem(TOKEN_KEY) ?? "";
}

export function saveSettings(apiUrl: string, token: string): void {
  const s = storage();
  if (!s) return;
  if (apiUrl.trim()) s.setItem(URL_KEY, apiUrl.trim());
  else s.removeItem(URL_KEY);
  if (token.trim()) s.setItem(TOKEN_KEY, token.trim());
  else s.removeItem(TOKEN_KEY);
  window.dispatchEvent(new Event(SETTINGS_EVENT));
}
