"use client";

import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { DEFAULT_API_URL, getApiUrlOverride, getToken, saveSettings } from "@/lib/config";
import type { Health, Me } from "@/lib/types";
import { useIsClient } from "@/lib/useApi";
import { btn, Card, ErrorBox, hintCls, inputCls, labelCls, PageHeader } from "@/components/ui";

export default function SettingsPage() {
  const isClient = useIsClient();
  return (
    <>
      <PageHeader title="Settings" description="Stored in this browser only (localStorage)." />
      {isClient ? <SettingsForm /> : null}
    </>
  );
}

function SettingsForm() {
  const [url, setUrl] = useState(getApiUrlOverride);
  const [token, setToken] = useState(getToken);
  const [show, setShow] = useState(false);
  const [saved, setSaved] = useState(false);
  const [test, setTest] = useState<{ health: Health; me: Me } | null>(null);
  const [error, setError] = useState<unknown>(null);

  async function save(e: FormEvent) {
    e.preventDefault();
    if (url.trim()) {
      try {
        const u = new URL(url.trim());
        if (!/^https?:$/.test(u.protocol)) throw new Error();
      } catch {
        setError(new Error("The API URL must be an http(s) URL, e.g. http://localhost:8000"));
        return;
      }
    }
    saveSettings(url, token);
    setSaved(true);
    await check();
  }

  async function check() {
    setError(null);
    setTest(null);
    try {
      const [health, me] = await Promise.all([api.health(), api.me()]);
      setTest({ health, me });
    } catch (err) {
      setError(err);
    }
  }

  return (
    <>
      <Card title="API connection" id="settings-api" className="max-w-2xl">
        <form onSubmit={save} className="space-y-4" aria-label="API settings">
          <div>
            <label htmlFor="set-url" className={labelCls}>API base URL</label>
            <input id="set-url" type="url" className={`${inputCls} font-mono`} value={url} onChange={(e) => { setUrl(e.target.value); setSaved(false); }} placeholder={DEFAULT_API_URL} aria-describedby="set-url-hint" />
            <p id="set-url-hint" className={hintCls}>
              Leave empty to use the build default <span className="font-mono">{DEFAULT_API_URL}</span> (from <span className="font-mono">NEXT_PUBLIC_USDE_API_URL</span>). The server must allow this
              site&apos;s origin in <span className="font-mono">USDE_CORS_ORIGINS</span>.
            </p>
          </div>
          <div>
            <label htmlFor="set-token" className={labelCls}>Bearer token</label>
            <div className="flex gap-2">
              <input id="set-token" type={show ? "text" : "password"} autoComplete="off" className={`${inputCls} font-mono`} value={token} onChange={(e) => { setToken(e.target.value); setSaved(false); }} aria-describedby="set-token-hint" />
              <button type="button" className={btn.secondary} onClick={() => setShow((s) => !s)} aria-pressed={show}>
                {show ? "Hide" : "Show"}
              </button>
            </div>
            <p id="set-token-hint" className={hintCls}>
              Only needed when the server sets <span className="font-mono">USDE_API_TOKENS</span>. Sent as <span className="font-mono">Authorization: Bearer …</span>. Anyone with access to this browser
              profile can read it.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="submit" className={btn.primary}>
              Save
            </button>
            <button type="button" className={btn.secondary} onClick={check}>
              Test connection
            </button>
          </div>
          {saved ? <p role="status" className="text-sm text-emerald-900">Saved.</p> : null}
          <ErrorBox error={error} title="Connection test failed" />
          {test ? (
            <p role="status" className="rounded-md border border-emerald-300 bg-emerald-50 p-3 text-sm text-emerald-950">
              Connected: API {test.health.status}, version {test.health.version}; signed in as <strong>{test.me.name}</strong> (role {test.me.role}).
            </p>
          ) : null}
        </form>
      </Card>
    </>
  );
}
