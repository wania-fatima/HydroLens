import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DetectionOverlay } from "../pages/ResultPage.jsx";
import { validateFile } from "../pages/UploadPage.jsx";

const fileOf = (name, type, bytes = 100) => new File([new Uint8Array(bytes)], name, { type });

describe("validateFile (FR3.3, checked before upload)", () => {
  it("rejects unsupported formats and names the file", async () => {
    expect(await validateFile(fileOf("deep_trench.tiff", "image/tiff"))).toBe(
      "File deep_trench.tiff is not supported. Please upload a JPEG or PNG image.",
    );
  });
  it("rejects a mismatched extension", async () => {
    expect(await validateFile(fileOf("photo.png", "image/jpeg"))).toMatch(/not supported/);
  });
  it("rejects files over 10 MB with the fix in the message (USE-2)", async () => {
    expect(await validateFile(fileOf("big.jpg", "image/jpeg", 10 * 1024 * 1024 + 1))).toBe(
      "File big.jpg exceeds 10 MB. Please upload a smaller image.",
    );
  });
  it("rejects empty files", async () => {
    expect(await validateFile(fileOf("empty.png", "image/png", 0))).toMatch(/is empty/);
  });
});

describe("DetectionOverlay (FR2.4, FR2.5)", () => {
  it("draws one colour-coded, labelled box per detection", () => {
    const dets = [
      { class_name: "echinus", confidence: 0.94, bbox: { x1: 10, y1: 40, x2: 110, y2: 140 } },
      { class_name: "starfish", confidence: 0.912, bbox: { x1: 200, y1: 60, x2: 260, y2: 120 } },
    ];
    const { container } = render(<DetectionOverlay width={1024} height={768} detections={dets} />);
    const svg = container.querySelector("svg");
    expect(svg.getAttribute("viewBox")).toBe("0 0 1024 768"); // boxes use processed-image pixels
    const texts = [...svg.querySelectorAll("text")].map((t) => t.textContent);
    expect(texts).toEqual(["Echinus 94%", "Starfish 91%"]); // UI-6: never colour alone
    const outlines = [...svg.querySelectorAll("rect")].filter((r) => r.getAttribute("fill") === "none");
    expect(outlines.map((r) => r.getAttribute("stroke"))).toEqual(["#f97316", "#eab308"]); // UI-4 colours
  });
});
