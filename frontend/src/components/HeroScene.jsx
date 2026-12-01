// Animated hero for the sign-in page (Mockup M1): the reef photo drifts slowly (Ken Burns),
// light rays shimmer from the surface, caustic light ripples and bubbles rise. All motion is CSS,
// and it stops for users who prefer reduced motion (see styles.css).
import hero from "../assets/hero.webp";

// [left %, size px, duration s, delay s]: fixed values so the scene is identical on every load
const BUBBLES = [
  [12, 6, 9, 0], [22, 4, 7, 2.5], [31, 8, 11, 1], [44, 5, 8, 4], [57, 7, 10, 0.5],
  [63, 4, 6.5, 3], [72, 9, 12, 2], [81, 5, 8.5, 5], [88, 6, 9.5, 1.5], [50, 3, 6, 6],
];

export default function HeroScene() {
  return (
    <div className="hero-scene" role="img" aria-label="Sunlight streaming into a coral reef full of orange fish">
      <img src={hero} alt="" className="hs-photo" draggable="false" />
      <div className="hs-rays" aria-hidden="true" />
      <div className="hs-caustics" aria-hidden="true" />
      <div className="hs-bubbles" aria-hidden="true">
        {BUBBLES.map(([left, size, dur, delay], i) => (
          <span key={i} style={{ left: `${left}%`, width: size, height: size, animationDuration: `${dur}s`, animationDelay: `${delay}s` }} />
        ))}
      </div>
      <div className="hs-vignette" aria-hidden="true" />
    </div>
  );
}
