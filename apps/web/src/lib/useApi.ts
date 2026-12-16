"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { getApiUrl, SETTINGS_EVENT } from "./config";

export interface ApiState<T> {
  data: T | undefined;
  error: unknown;
  loading: boolean;
  reload: () => void;
}

/**
 * Run an async loader on mount and whenever `deps` change (or the API settings change).
 * Pass `null` as the loader to skip loading.
 */
export function useApi<T>(loader: (() => Promise<T>) | null, deps: unknown[] = []): ApiState<T> {
  const [data, setData] = useState<T | undefined>(undefined);
  const [error, setError] = useState<unknown>(undefined);
  const [loading, setLoading] = useState<boolean>(loader !== null);
  const [tick, setTick] = useState(0);
  const loaderRef = useRef(loader);
  useLayoutEffect(() => {
    loaderRef.current = loader;
  });

  useEffect(() => {
    const onChange = () => setTick((t) => t + 1);
    window.addEventListener(SETTINGS_EVENT, onChange);
    return () => window.removeEventListener(SETTINGS_EVENT, onChange);
  }, []);

  useEffect(() => {
    const fn = loaderRef.current;
    if (!fn) {
      setLoading(false);
      return;
    }
    let alive = true;
    setLoading(true);
    setError(undefined);
    fn().then(
      (d) => {
        if (alive) {
          setData(d);
          setLoading(false);
        }
      },
      (e) => {
        if (alive) {
          setError(e);
          setLoading(false);
        }
      },
    );
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, loader === null, ...deps]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload };
}

function subscribeSettings(cb: () => void): () => void {
  window.addEventListener(SETTINGS_EVENT, cb);
  return () => window.removeEventListener(SETTINGS_EVENT, cb);
}

/** The effective API base URL, re-rendered when Settings change ("" during server rendering). */
export function useApiUrl(): string {
  return useSyncExternalStore(subscribeSettings, getApiUrl, () => "");
}

const noopSubscribe = () => () => undefined;

/** False during server rendering and hydration, true afterwards (for browser-only state such as localStorage). */
export function useIsClient(): boolean {
  return useSyncExternalStore(noopSubscribe, () => true, () => false);
}
