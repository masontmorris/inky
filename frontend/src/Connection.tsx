import { useEffect, useState, type ReactNode } from "react";
import { connect } from "./api";

type State = "checking" | "offline" | "locked" | "ready";

export default function Connection({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>("checking");
  const [started, setStarted] = useState(false);
  const [message, setMessage] = useState("");

  async function check(key = "") {
    setState("checking");
    try {
      if (!(await connect(key))) {
        setMessage(key ? "The key didn’t match. Check the server terminal." : "");
        setState("locked");
        return;
      }
      setStarted(true);
      setState("ready");
    } catch {
      setState("offline");
    }
  }

  useEffect(() => {
    const lock = () => setState("locked");
    window.addEventListener("inky-locked", lock);
    void check();
    return () => window.removeEventListener("inky-locked", lock);
  }, []);

  return (
    <>
      {started && children}
      {state !== "ready" && (
        <div className="pair-screen" onKeyDown={(e) => e.stopPropagation()}>
          <form className="pair-panel" onSubmit={(e) => {
            e.preventDefault();
            const key = new FormData(e.currentTarget).get("key");
            void check(String(key || "").trim());
          }}>
            <img src="/inky-icon.svg" alt="" width="42" height="42" />
            <h1>{state === "offline" ? "Server unavailable" : state === "locked" ? "Pair with Inky" : "Connecting…"}</h1>
            {state === "offline" && <>
              <p>Check that Inky is running and both devices are connected to the same tailnet.</p>
              <button type="submit">Retry</button>
            </>}
            {state === "locked" && <>
              <label htmlFor="pair-key">Enter the pairing key shown on the server.</label>
              <input id="pair-key" name="key" type="password" autoComplete="off" required autoFocus />
              {message && <p role="alert">{message}</p>}
              <button type="submit">Connect</button>
            </>}
          </form>
        </div>
      )}
    </>
  );
}
