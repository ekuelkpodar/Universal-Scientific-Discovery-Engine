"use client";

import type { ParameterSpec } from "@/lib/types";
import { hintCls, inputCls, labelCls } from "./ui";

export type ParamValues = Record<string, string>;

function choicesOf(spec: ParameterSpec): unknown[] | null {
  const c = spec.choices ?? spec.enum;
  return Array.isArray(c) && c.length ? c : null;
}

function kind(spec: ParameterSpec): "int" | "float" | "bool" | "choice" | "str" | "json" {
  if (choicesOf(spec)) return "choice";
  switch (spec.type) {
    case "int":
      return "int";
    case "float":
      return "float";
    case "bool":
      return "bool";
    case "str":
      return "str";
    default:
      return "json";
  }
}

function defaultText(spec: ParameterSpec): string | null {
  if (!("default" in spec)) return null;
  const d = spec.default;
  return typeof d === "string" ? d : JSON.stringify(d);
}

/**
 * Convert form strings into the `configuration` object. Empty fields are omitted so the module
 * applies its own documented default.
 */
export function buildConfiguration(params: Record<string, ParameterSpec>, values: ParamValues): { config: Record<string, unknown>; errors: string[] } {
  const config: Record<string, unknown> = {};
  const errors: string[] = [];
  for (const [name, spec] of Object.entries(params)) {
    const raw = (values[name] ?? "").trim();
    if (!raw) {
      if (spec.required) errors.push(`${name} is required`);
      continue;
    }
    const k = kind(spec);
    if (k === "int" || k === "float") {
      const n = Number(raw);
      if (!Number.isFinite(n) || (k === "int" && !Number.isInteger(n))) errors.push(`${name} must be ${k === "int" ? "an integer" : "a number"}`);
      else config[name] = n;
    } else if (k === "bool") {
      config[name] = raw === "true";
    } else if (k === "choice") {
      const c = choicesOf(spec)!;
      config[name] = c.find((x) => String(x) === raw) ?? raw;
    } else if (k === "str") {
      config[name] = raw;
    } else {
      try {
        config[name] = JSON.parse(raw);
      } catch {
        // Bare words such as `auto` are accepted as strings.
        if (/^[A-Za-z_][\w.-]*$/.test(raw)) config[name] = raw;
        else errors.push(`${name} must be valid JSON (type ${spec.type ?? "unspecified"})`);
      }
    }
  }
  return { config, errors };
}

export function ParamForm({ params, values, onChange, idPrefix }: { params: Record<string, ParameterSpec>; values: ParamValues; onChange: (v: ParamValues) => void; idPrefix: string }) {
  const entries = Object.entries(params);
  if (!entries.length) return <p className="text-sm text-slate-600">This algorithm declares no parameters.</p>;
  const set = (name: string, v: string) => onChange({ ...values, [name]: v });
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {entries.map(([name, spec]) => {
        const id = `${idPrefix}-${name}`;
        const k = kind(spec);
        const def = defaultText(spec);
        const hint = [spec.type ? `type ${spec.type}` : null, def !== null ? `default ${def}` : null, spec.required ? "required" : null].filter(Boolean).join(" · ");
        const value = values[name] ?? "";
        return (
          <div key={name}>
            <label htmlFor={id} className={labelCls}>
              <span className="font-mono">{name}</span>
              {spec.required ? <span className="ml-1 text-red-700">*</span> : null}
            </label>
            {k === "bool" ? (
              <select id={id} className={inputCls} value={value} onChange={(e) => set(name, e.target.value)}>
                <option value="">module default{def !== null ? ` (${def})` : ""}</option>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            ) : k === "choice" ? (
              <select id={id} className={inputCls} value={value} onChange={(e) => set(name, e.target.value)}>
                <option value="">module default{def !== null ? ` (${def})` : ""}</option>
                {choicesOf(spec)!.map((c) => (
                  <option key={String(c)} value={String(c)}>
                    {String(c)}
                  </option>
                ))}
              </select>
            ) : (
              <input
                id={id}
                className={`${inputCls} ${k === "json" ? "font-mono" : ""}`}
                type={k === "int" || k === "float" ? "number" : "text"}
                step={k === "int" ? 1 : "any"}
                value={value}
                required={spec.required === true}
                placeholder={def ?? (k === "json" ? "JSON value (optional)" : "")}
                onChange={(e) => set(name, e.target.value)}
                aria-describedby={`${id}-hint`}
              />
            )}
            <p id={`${id}-hint`} className={hintCls}>
              {spec.description ? `${spec.description}. ` : ""}
              {hint}
              {k === "json" ? " · enter JSON" : ""}
            </p>
          </div>
        );
      })}
    </div>
  );
}
