import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import BeforeAfter from "../components/BeforeAfter.jsx";
import DetectionOverlay from "../components/DetectionOverlay.jsx";
import { clampView, zoomAt } from "../pages/ComparePage.jsx";

describe("synchronised zoom maths (FR5.2)", () => {
  it("keeps the point under the cursor fixed while zooming", () => {
    const v = zoomAt({ scale: 1, x: 0, y: 0 }, 2, 100, 50, 400, 300);
    expect(v.scale).toBe(2);
    // image point under the cursor before: (100, 50); after: (100 - x) / scale must still be 100
    expect((100 - v.x) / v.scale).toBeCloseTo(100);
    expect((50 - v.y) / v.scale).toBeCloseTo(50);
  });
  it("never zooms below 100% or above 800%", () => {
    expect(zoomAt({ scale: 1, x: 0, y: 0 }, 0.5, 0, 0, 400, 300).scale).toBe(1);
    expect(zoomAt({ scale: 7, x: 0, y: 0 }, 2, 0, 0, 400, 300).scale).toBe(8);
  });
  it("does not let the image be dragged out of view", () => {
    expect(clampView({ scale: 2, x: 50, y: -999 }, 400, 300)).toEqual({ scale: 2, x: 0, y: -300 });
  });
});

describe("before/after slider", () => {
  it("reveals the original as the slider moves", () => {
    render(<BeforeAfter beforeUrl="a.png" afterUrl="b.png" width={800} height={450} />);
    const before = screen.getByAltText("Original");
    expect(before.style.clipPath).toBe("inset(0 50% 0 0)");
    fireEvent.change(screen.getByRole("slider"), { target: { value: "80" } });
    expect(before.style.clipPath).toBe("inset(0 20% 0 0)");
  });
});

describe("detection highlight", () => {
  const dets = [
    { class_name: "scallop", confidence: 0.9, bbox: { x1: 0, y1: 0, x2: 10, y2: 10 } },
    { class_name: "holothurian", confidence: 0.88, bbox: { x1: 20, y1: 20, x2: 40, y2: 40 } },
  ];
  it("reports hover and dims the other boxes", () => {
    const onActive = vi.fn();
    const { container, rerender } = render(<DetectionOverlay width={100} height={100} detections={dets} onActive={onActive} />);
    fireEvent.mouseEnter(container.querySelectorAll("g.det")[1]);
    expect(onActive).toHaveBeenCalledWith(1);
    rerender(<DetectionOverlay width={100} height={100} detections={dets} active={1} onActive={onActive} />);
    expect(container.querySelector("svg")).toHaveClass("has-active");
    expect(container.querySelectorAll("g.det")[1]).toHaveClass("is-active");
    expect(container.querySelector("g.det title").textContent).toBe("Scallop 90% confidence"); // hover tooltip
  });
});
