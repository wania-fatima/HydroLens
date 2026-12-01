// Live password-strength estimate for the Create Account form (guidance only; the server
// enforces the real minimum: 8+ characters with a letter and a number).
const COMMON = ["password", "12345678", "qwerty", "letmein", "welcome", "hydrolens", "iloveyou", "abc12345"];

export function passwordStrength(pw) {
  if (!pw) return { score: 0, label: "", hint: "" };
  let score = 0;
  if (pw.length >= 8) score++;
  if (pw.length >= 12) score++;
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score++;
  if (/\d/.test(pw)) score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  const lower = pw.toLowerCase();
  if (COMMON.some((c) => lower.includes(c)) || /^(.)\1+$/.test(pw)) score = Math.min(score, 1);
  if (pw.length < 8) score = Math.min(score, 1);

  const levels = [
    { label: "Too weak", hint: "Use at least 8 characters with a letter and a number." },
    { label: "Weak", hint: "Add more characters, or mix in numbers and symbols." },
    { label: "Fair", hint: "Good start. A longer password is harder to guess." },
    { label: "Good", hint: "Strong enough. Adding a symbol makes it even better." },
    { label: "Strong", hint: "Great password." },
  ];
  const level = Math.min(4, Math.max(0, score - 1));
  return { score: level, ...levels[level] };
}
