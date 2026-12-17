// 👑 Crown button: a Lucide crown icon and its coronation animation (the crown rises out of the button, drops back with a bounce, gold rays,
// ring and sparks). Glia seed hall_of_fame, used by mansion.html. crownIcon(size) -> svg markup; crownBurst(el) plays it from el.
(function () {
  const PATHS = '<path d="M11.562 3.266a.5.5 0 0 1 .876 0L15.39 8.87a1 1 0 0 0 1.516.294L21.183 5.5a.5.5 0 0 1 .798.519l-2.834 10.246a1 1 0 0 1-.956.734H5.81a1 1 0 0 1-.957-.734L2.02 6.02a.5.5 0 0 1 .798-.519l4.276 3.664a1 1 0 0 0 1.516-.294z"/><path d="M5 21h14"/>';
  window.crownIcon = (s = 16) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${PATHS}</svg>`;
  const css = document.createElement('style');
  css.textContent = `.cr-fx{position:fixed;z-index:9998;pointer-events:none}
  .cr-fly{z-index:9999;color:#ffd75e;filter:drop-shadow(0 0 8px #ffb52e) drop-shadow(0 0 22px #ff8a3d)} .cr-fly path{fill:rgba(255,205,80,.35)}
  .cr-ring{border:3px solid #ffd75e;border-radius:50%} .cr-ray{height:3px;border-radius:3px;background:linear-gradient(90deg,transparent,#ffe9a0,transparent);transform-origin:0 50%}
  .cr-p{border-radius:50%}`;
  document.head.append(css);
  const rnd = (a, b) => a + Math.random() * (b - a);
  const add = (cls, style, html = '') => { const d = document.createElement('div'); d.className = 'cr-fx ' + cls; d.innerHTML = html; Object.assign(d.style, style); document.body.append(d); return d; };
  const run = (d, frames, opt) => { d.animate(frames, { fill: 'both', ...opt }).onfinish = () => d.remove(); };
  window.crownBurst = function (el) {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const b = el.getBoundingClientRect(), x = b.left + b.width / 2, y = b.top + b.height / 2, S = 64, LAND = 620;
    run(add('cr-fly', { left: x - S / 2 + 'px', top: y - S / 2 + 'px' }, crownIcon(S)), [
      { transform: 'translateY(0) scale(.3)', opacity: 0, easing: 'cubic-bezier(.2,.8,.3,1)' },
      { transform: 'translateY(-46px) scale(1.25) rotate(-10deg)', opacity: 1, offset: .3, easing: 'ease-in-out' },
      { transform: 'translateY(-50px) scale(1.25) rotate(8deg)', opacity: 1, offset: .42, easing: 'cubic-bezier(.6,0,.9,.4)' },
      { transform: 'translateY(0) scale(1)', opacity: 1, offset: .56, easing: 'ease-out' },
      { transform: 'translateY(-12px) scale(1.04)', opacity: 1, offset: .68, easing: 'ease-in' },
      { transform: 'translateY(0) scale(1)', opacity: 1, offset: .78 }, { transform: 'translateY(0) scale(.35)', opacity: 0 }], { duration: LAND / .56 });
    run(add('cr-ring', { left: x - 20 + 'px', top: y - 20 + 'px', width: '40px', height: '40px' }),
      [{ transform: 'scale(.3)', opacity: 1 }, { transform: 'scale(3.4)', opacity: 0 }], { duration: 750, delay: LAND, easing: 'ease-out' });
    for (let k = 0; k < 12; k++) {
      const a = k * 30;
      run(add('cr-ray', { left: x + 'px', top: y - 1.5 + 'px', width: '46px' }), [{ transform: `rotate(${a}deg) translateX(14px) scaleX(.2)`, opacity: 0 },
        { transform: `rotate(${a}deg) translateX(26px) scaleX(1)`, opacity: 1, offset: .35 }, { transform: `rotate(${a}deg) translateX(70px) scaleX(.2)`, opacity: 0 }], { duration: 650, delay: LAND, easing: 'ease-out' });
    }
    for (let k = 0; k < 26; k++) {
      const s = rnd(3, 7), a = rnd(0, Math.PI * 2), d = rnd(45, 130);
      run(add('cr-p', { left: x - s / 2 + 'px', top: y - s / 2 + 'px', width: s + 'px', height: s + 'px', background: ['#ffd75e', '#fff2b8', '#ff9a2e', '#f08aa8'][k % 4] }),
        [{ transform: 'translate(0,0)', opacity: 0 }, { opacity: 1, offset: .05 }, { transform: `translate(${Math.cos(a) * d}px,${Math.sin(a) * d + 30}px)`, opacity: 0 }],
        { duration: rnd(600, 1100), delay: LAND, easing: 'cubic-bezier(.2,.8,.3,1)' });
    }
  };
})();
