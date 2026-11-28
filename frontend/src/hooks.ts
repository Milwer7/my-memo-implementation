import { useCallback, useEffect, useRef, useState } from "react";
import { api, Job } from "./api";

/** Load data once (and on demand via `reload`). */
export function useLoad<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  const reload = useCallback(async () => {
    setLoading(true);
    try {
      setData(await fnRef.current());
      setError(null);
    } catch (e) {
      setError(String((e as Error).message ?? e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error, loading, reload, setData };
}

export const isActive = (j: Job | null | undefined) => !!j && (j.status === "pending" || j.status === "running");

/**
 * Tracks the most recent job of `kind` for a project and polls it while it runs.
 * `track(job)` starts following a freshly submitted job.
 */
export function useProjectJob(projectId: string, kind: Job["kind"], onFinish?: (j: Job) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const finishRef = useRef(onFinish);
  finishRef.current = onFinish;

  useEffect(() => {
    let alive = true;
    api
      .jobs(projectId)
      .then((js) => alive && setJob(js.find((j) => j.kind === kind) ?? null))
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [projectId, kind]);

  useEffect(() => {
    if (!isActive(job)) return;
    const t = setInterval(async () => {
      try {
        const j = await api.job(job!.id);
        setJob(j);
        if (!isActive(j)) finishRef.current?.(j);
      } catch {
        /* backend restarting */
      }
    }, 1500);
    return () => clearInterval(t);
  }, [job?.id, job?.status]);

  return { job, track: setJob };
}
