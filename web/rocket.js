// 🚀 Hyperlike button: a Lucide rocket icon and its launch animation (shake, ignite, blast off up-right with a flame trail,
// smoke puffs and sparks). Shared by training.html and mansion.html. rocketIcon(size) -> svg markup; rocketLaunch(el) plays it from el.
(function () {
  const PATHS = '<path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/><path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/>';
  window.rocketIcon = (s = 16) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${PATHS}</svg>`;
  const css = document.createElement('style');
  css.textContent = `.rk-fly{position:fixed;z-index:9999;pointer-events:none;color:#ffd36b;filter:drop-shadow(0 0 10px #ff8a3d) drop-shadow(0 0 22px #ff3d7f)}
  .rk-p{position:fixed;z-index:9998;pointer-events:none;border-radius:50%}
  .rk-ring{position:fixed;z-index:9998;pointer-events:none;border:3px solid #ffb34d;border-radius:50%}
  @media (prefers-reduced-motion: reduce){.rk-fly,.rk-p,.rk-ring{display:none}}`;
  document.head.append(css);
  const rnd = (a, b) => a + Math.random() * (b - a);
  window.rocketLaunch = function (el) {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const b = el.getBoundingClientRect(), x0 = b.left + b.width / 2, y0 = b.top + b.height / 2, S = 46;
    const r = document.createElement('div'); r.className = 'rk-fly'; r.innerHTML = rocketIcon(S);
    Object.assign(r.style, { left: x0 - S / 2 + 'px', top: y0 - S / 2 + 'px' }); document.body.append(r);
    const dist = Math.hypot(innerWidth, innerHeight) + 200, T = 1300, IGN = 380;
    r.animate([{ transform: 'translate(0,0) scale(.4)', opacity: 0 }, { transform: 'translate(0,0) scale(1.15)', opacity: 1, offset: .12 },
      { transform: 'translate(-2px,2px) scale(1) rotate(-4deg)', offset: .18 }, { transform: 'translate(2px,-1px) scale(1) rotate(4deg)', offset: .23 },
      { transform: 'translate(-2px,1px) scale(1) rotate(-3deg)', offset: .28 }, { transform: 'translate(-6px,6px) scale(.95)', offset: IGN / T },
      { transform: `translate(${dist * .7}px,${-dist * .7}px) scale(1.6)`, opacity: 1 }],
      { duration: T, easing: 'cubic-bezier(.55,0,.85,.35)', fill: 'forwards' }).onfinish = () => r.remove();
    const ring = document.createElement('div'); ring.className = 'rk-ring'; document.body.append(ring);
    Object.assign(ring.style, { left: x0 - 20 + 'px', top: y0 - 20 + 'px', width: '40px', height: '40px' });
    ring.animate([{ transform: 'scale(.3)', opacity: 0 }, { transform: 'scale(.3)', opacity: .9, offset: IGN / 900 }, { transform: 'scale(3.2)', opacity: 0 }],
      { duration: 900, easing: 'ease-out' }).onfinish = () => ring.remove();
    const t0 = performance.now() + IGN;
    const puff = () => {  // flame and smoke from the rocket's tail while it climbs
      const now = performance.now(); if (now > t0 + T - IGN || !r.isConnected) return;
      const q = r.getBoundingClientRect(), tx = q.left + q.width * .18, ty = q.top + q.height * .82;
      for (let k = 0; k < 3; k++) {
        const fire = k < 2, s = fire ? rnd(6, 12) : rnd(12, 22), p = document.createElement('div'); p.className = 'rk-p';
        Object.assign(p.style, { left: tx - s / 2 + 'px', top: ty - s / 2 + 'px', width: s + 'px', height: s + 'px',
          background: fire ? `radial-gradient(circle,#fff6c2,${Math.random() < .5 ? '#ff9a2e' : '#ff4d6d'} 70%,transparent)` : 'radial-gradient(circle,rgba(220,210,255,.55),transparent 70%)' });
        document.body.append(p);
        p.animate([{ transform: 'translate(0,0) scale(1)', opacity: fire ? 1 : .7 }, { transform: `translate(${rnd(-50, -10)}px,${rnd(10, 50)}px) scale(${fire ? .2 : 2.4})`, opacity: 0 }],
          { duration: fire ? rnd(300, 500) : rnd(700, 1100), easing: 'ease-out' }).onfinish = () => p.remove();
      }
      requestAnimationFrame(puff);
    };
    setTimeout(() => requestAnimationFrame(puff), IGN);
    setTimeout(() => { for (let k = 0; k < 18; k++) {  // sparks at ignition
      const p = document.createElement('div'), s = rnd(3, 6), a = rnd(0, Math.PI * 2), d = rnd(40, 110); p.className = 'rk-p';
      Object.assign(p.style, { left: x0 + 'px', top: y0 + 'px', width: s + 'px', height: s + 'px', background: ['#ffd36b', '#ff8a3d', '#ff4d9d', '#b18cff'][k % 4] });
      document.body.append(p);
      p.animate([{ transform: 'translate(0,0)', opacity: 1 }, { transform: `translate(${Math.cos(a) * d}px,${Math.sin(a) * d}px)`, opacity: 0 }],
        { duration: rnd(450, 800), easing: 'cubic-bezier(.2,.8,.3,1)' }).onfinish = () => p.remove();
    } }, IGN - 40);
  };
})();
