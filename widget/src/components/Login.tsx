import { FormEvent, useState } from "react";
import { login } from "../api";

interface Props {
  primaryColor: string;
  onLoggedIn: (token: string) => void;
}

export function Login({ primaryColor, onLoggedIn }: Props) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const token = await login(email, password);
      onLoggedIn(token);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="mcopilot-login" onSubmit={onSubmit}>
      <h2>Sign in</h2>
      <p className="mcopilot-subtle">Maintainer access required.</p>
      <label>
        <span>Email</span>
        <input
          type="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          autoComplete="email"
        />
      </label>
      <label>
        <span>Password</span>
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          autoComplete="current-password"
        />
      </label>
      {error && <div className="mcopilot-error">{error}</div>}
      <button
        type="submit"
        disabled={busy}
        style={{ backgroundColor: primaryColor }}
      >
        {busy ? "Signing in…" : "Sign in"}
      </button>
    </form>
  );
}
