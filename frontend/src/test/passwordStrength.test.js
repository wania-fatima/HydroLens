import { describe, expect, it } from "vitest";
import { passwordStrength } from "../passwordStrength.js";

describe("passwordStrength", () => {
  it("is empty for no password", () => {
    expect(passwordStrength("").label).toBe("");
  });
  it("rates short or common passwords as weak", () => {
    expect(passwordStrength("abc1").score).toBe(0);
    expect(passwordStrength("password123").score).toBeLessThanOrEqual(1);
    expect(passwordStrength("aaaaaaaaaaaa").score).toBeLessThanOrEqual(1);
  });
  it("rises with length and variety", () => {
    const fair = passwordStrength("ocean1234").score;
    const strong = passwordStrength("Coral-Reef-2026!").score;
    expect(strong).toBeGreaterThan(fair);
    expect(passwordStrength("Coral-Reef-2026!").label).toBe("Strong");
  });
});
