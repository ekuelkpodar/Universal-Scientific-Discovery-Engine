import Link from "next/link";

export default function NotFound() {
  return (
    <div className="py-16 text-center">
      <h1 className="text-xl font-semibold text-slate-900">Page not found</h1>
      <p className="mt-2 text-sm text-slate-600">
        <Link href="/" className="text-teal-800 underline">
          Back to the dashboard
        </Link>
      </p>
    </div>
  );
}
