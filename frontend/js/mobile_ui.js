/**
 * Mobile-Only UI & Android/iOS PWA Controller (v3.7)
 * Strictly enhances phone viewports (<= 900px) and PWA installability without touching desktop logic.
 */
(function () {
  const MOBILE_BP = 900;
  const isMobile = () => window.innerWidth <= MOBILE_BP;
  let deferredInstallPrompt = null;

  // 1. Register Root Service Worker so Chrome Android enables native WebAPK installation
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch((err) => {
        console.debug('SW registration skipped:', err);
      });
    });
  }

  // 2. Capture Android Chrome `beforeinstallprompt` for 1-tap "📲 Install" button
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    const btn = document.getElementById('mobile-install-btn');
    if (btn) btn.classList.remove('hidden');
  });

  window.addEventListener('appinstalled', () => {
    deferredInstallPrompt = null;
    const btn = document.getElementById('mobile-install-btn');
    if (btn) btn.classList.add('hidden');
  });

  function closeMobileRadar() {
    const drawer = document.getElementById('radar-drawer');
    const radarBtn = document.getElementById('mbn-radar-btn');
    if (drawer) {
      drawer.classList.remove('mobile-radar-open');
      drawer.classList.remove('collapsed');
    }
    if (radarBtn) radarBtn.classList.remove('active');
  }

  function syncBottomNavActive() {
    const activeDesktop = document.querySelector('#main-nav-tabs .main-nav-tab.active');
    const tab = activeDesktop?.dataset?.tab || 'tf15m';
    const drawerOpen = document.getElementById('radar-drawer')?.classList.contains('mobile-radar-open');

    document.querySelectorAll('#mobile-bottom-nav .mbn-btn[data-mbn-tab]').forEach((btn) => {
      const target = btn.dataset.mbnTab;
      let isMatch = false;
      if (target === 'tf15m') isMatch = tab === 'tf15m' || tab === 'tf1h';
      else if (target === 'tf5m') isMatch = tab === 'tf5m' || tab === 'tf3m';
      else if (target === 'majors') isMatch = tab === 'majors' || tab === 'movers';
      else isMatch = target === tab;
      btn.classList.toggle('active', !drawerOpen && isMatch);
    });
  }

  function syncBadges() {
    const map = [
      ['nav-pred-count', 'mbn-pred-cnt'],
      ['nav-maj-count', 'mbn-maj-cnt'],
      ['nav-sqz-count', 'mbn-sqz-cnt'],
    ];
    for (const [srcId, dstId] of map) {
      const src = document.getElementById(srcId);
      const dst = document.getElementById(dstId);
      if (!src || !dst) continue;
      const val = (src.textContent || '0').trim();
      dst.textContent = val;
      dst.classList.toggle('hidden', !val || val === '0');
    }
  }

  function triggerMobileChartResize() {
    if (!isMobile()) return;
    window.dispatchEvent(new Event('resize'));
    if (window.PerpPulseCharts?.redrawAll) window.PerpPulseCharts.redrawAll();
    if (window.PerpPulseScalpTab?.isActive && window.PerpPulseScalpTab.onTabReveal) {
      window.PerpPulseScalpTab.onTabReveal();
    }
  }

  function initMobileUi() {
    // Wire 1-tap Android Install button
    const installBtn = document.getElementById('mobile-install-btn');
    if (installBtn) {
      if (deferredInstallPrompt) installBtn.classList.remove('hidden');
      installBtn.addEventListener('click', async () => {
        if (!deferredInstallPrompt) return;
        deferredInstallPrompt.prompt();
        try {
          await deferredInstallPrompt.userChoice;
        } catch (_err) {
          /* ignore */
        }
        deferredInstallPrompt = null;
        installBtn.classList.add('hidden');
      });
    }

    const nav = document.getElementById('mobile-bottom-nav');
    if (!nav) return;

    // Wire bottom nav buttons directly to existing desktop nav tabs (zero duplicated logic)
    nav.querySelectorAll('.mbn-btn[data-mbn-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        closeMobileRadar();
        const targetTab = btn.dataset.mbnTab;
        const desktopBtn = document.querySelector(`#main-nav-tabs .main-nav-tab[data-tab="${targetTab}"]`);
        if (desktopBtn) desktopBtn.click();
        window.scrollTo({ top: 0, behavior: 'smooth' });
        setTimeout(() => {
          syncBottomNavActive();
          triggerMobileChartResize();
        }, 100);
      });
    });

    // Wire mobile Radar sheet toggle
    const radarBtn = document.getElementById('mbn-radar-btn');
    const drawer = document.getElementById('radar-drawer');
    if (radarBtn && drawer) {
      radarBtn.addEventListener('click', () => {
        const willOpen = !drawer.classList.contains('mobile-radar-open');
        drawer.classList.toggle('mobile-radar-open', willOpen);
        drawer.classList.remove('collapsed');
        radarBtn.classList.toggle('active', willOpen);
        syncBottomNavActive();
      });

      const tbody = document.getElementById('radar-tbody');
      if (tbody) {
        tbody.addEventListener('click', () => {
          if (isMobile() && drawer.classList.contains('mobile-radar-open')) {
            closeMobileRadar();
            syncBottomNavActive();
            window.scrollTo({ top: 0, behavior: 'smooth' });
            setTimeout(triggerMobileChartResize, 120);
          }
        });
      }

      const toggleBtn = document.getElementById('btn-drawer-collapse') || document.getElementById('drawer-toggle-btn');
      if (toggleBtn) {
        toggleBtn.addEventListener('click', (ev) => {
          if (isMobile() && drawer.classList.contains('mobile-radar-open')) {
            ev.stopImmediatePropagation();
            closeMobileRadar();
            syncBottomNavActive();
          }
        }, true);
      }
    }

    // Observe desktop tab clicks & badge count updates so mobile bar stays 100% synced
    const mainTabs = document.getElementById('main-nav-tabs');
    if (mainTabs) {
      mainTabs.addEventListener('click', () => {
        if (isMobile()) {
          closeMobileRadar();
          setTimeout(triggerMobileChartResize, 100);
        }
        setTimeout(syncBottomNavActive, 30);
      });
    }

    window.addEventListener('orientationchange', () => {
      setTimeout(triggerMobileChartResize, 180);
    });

    const mo = new MutationObserver(() => {
      syncBadges();
      syncBottomNavActive();
    });
    for (const id of ['nav-pred-count', 'nav-maj-count', 'nav-sqz-count', 'main-nav-tabs']) {
      const el = document.getElementById(id);
      if (el) mo.observe(el, { childList: true, subtree: true, attributes: true, characterData: true });
    }

    syncBadges();
    syncBottomNavActive();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initMobileUi);
  } else {
    initMobileUi();
  }
})();
