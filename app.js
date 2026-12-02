/* ==========================================================================
   CARINE — Playful & Interactive Controls
   ========================================================================== */

(function () {
  // 1. Playful clickable YCB order chips in Hero
  const chips = document.querySelectorAll('.toy-chip');
  const toyHint = document.getElementById('toy-hint');
  const packedSet = new Set();

  chips.forEach((chip) => {
    chip.addEventListener('click', () => {
      const name = chip.dataset.item;
      if (packedSet.has(name)) {
        packedSet.delete(name);
        chip.classList.remove('packed');
      } else {
        packedSet.add(name);
        chip.classList.add('packed');
      }

      if (packedSet.size === 0) {
        toyHint.textContent = 'Click items to pack a customer order';
      } else if (packedSet.size === chips.length) {
        toyHint.textContent = 'Box full! All 5 order items queued for Carine.';
      } else {
        toyHint.textContent = `Order queued: ${Array.from(packedSet).join(', ')} (${packedSet.size}/5)`;
      }
    });
  });

  // 2. Hero Instant Mode Switch (VLM + Harness vs Policy Alone)
  const heroModes = {
    guided: {
      src: 'assets/videos/demo09_full_stack_s10001.mp4',
      poster: 'assets/images/poster_demo09.png',
      pill: '8/8 Gates · 0 Empty Drops · Unseen Scene',
      isBaseline: false,
      caption:
        '<strong>Guided on unseen seed 10001:</strong> Small VLM plans each step, wrist camera verifies the target, and servo checks retry missed grasps automatically.'
    },
    alone: {
      src: 'assets/videos/demo03_vla_alone.mp4',
      poster: 'assets/images/poster_demo03.png',
      pill: '0/4 Packed · No VLM · No Harness',
      isBaseline: true,
      caption:
        '<strong>Policy alone on unseen seed 10000:</strong> Without VLM step planning or harness checks, the early action policy stalls before completing the order.'
    }
  };

  const modeBtns = document.querySelectorAll('.mode-btn');
  const heroVideo = document.getElementById('hero-video');
  const heroPill = document.getElementById('hero-pill');
  const heroCaption = document.getElementById('hero-caption');

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = heroModes[btn.dataset.mode];
      if (!m) return;

      modeBtns.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');

      heroVideo.pause();
      heroVideo.src = m.src;
      heroVideo.poster = m.poster;
      heroVideo.load();
      heroVideo.play().catch(() => {});

      heroPill.textContent = m.pill;
      heroPill.classList.toggle('baseline', m.isBaseline);
      heroCaption.innerHTML = m.caption;
    });
  });

  // 3. Interactive 3-Stage Loop Playground + Auto-Animate
  const stages = [
    {
      title: 'System 3 builds the bench & trains System 1',
      text: 'In MuJoCo on GPU EGL (up to 1,744 FPS), System 3 generates 200 clean order-packing runs in ~17 minutes and trains SmolVLA (450M) across task, object, and step prompts.',
      pills: ['MuJoCo Sim', '200 Auto Demos', 'SmolVLA 450M', 'VLM Unfrozen'],
      img: 'assets/images/sim_scene_start.png',
      alt: 'Simulated SO-101 robot arm on MuJoCo order packing workbench'
    },
    {
      title: 'System 2 watches cameras; the harness catches mistakes',
      text: 'At run time, DeepSeek plans each step from overhead + wrist cameras, Grounding DINO confirms the right object, and servo load checks block empty drops and trigger retries.',
      pills: ['DeepSeek VLM', 'Fine-Tuned GDINO', 'Wrist ID Gate', 'Servo Grasp Check'],
      img: 'assets/images/gdino_detection.png',
      alt: 'Grounding DINO object detection boxes on the overhead robot bench camera'
    },
    {
      title: 'Every run feeds the next upgrade cycle',
      text: 'Recorded videos and gate traces go back to System 3, which improves all four parts of the stack—Data, Models, Environment, and Harness—so reliability climbs every deployment.',
      pills: ['+ Better Data', '+ Finer Models', '+ Richer Sim', '+ Smarter Harness'],
      img: 'assets/images/sim_scene_packed.png',
      alt: 'SO-101 robot arm with packed order inside wooden box'
    }
  ];

  const loopCards = document.querySelectorAll('.loop-card');
  const loopDetail = document.getElementById('loop-detail');
  const playLoopBtn = document.getElementById('play-loop-btn');
  let activeStage = 0;
  let loopTimer = null;

  function renderStage(idx) {
    activeStage = idx;
    const s = stages[idx];
    loopCards.forEach((c, i) => {
      c.classList.toggle('active', i === idx);
      c.setAttribute('aria-selected', String(i === idx));
    });

    loopDetail.innerHTML = `
      <div>
        <h3>${s.title}</h3>
        <p style="color: var(--ink-soft); margin: 10px 0 0;">${s.text}</p>
        <div class="detail-pills">
          ${s.pills.map((p) => `<span class="detail-pill">${p}</span>`).join('')}
        </div>
      </div>
      <div class="detail-visual">
        <img src="${s.img}" alt="${s.alt}" />
      </div>
    `;
  }

  loopCards.forEach((card) => {
    card.addEventListener('click', () => {
      stopAutoLoop();
      renderStage(Number(card.dataset.stage));
    });
  });

  function stopAutoLoop() {
    if (loopTimer) {
      clearInterval(loopTimer);
      loopTimer = null;
      playLoopBtn.textContent = '▶ Animate the Loop';
    }
  }

  playLoopBtn.addEventListener('click', () => {
    if (loopTimer) {
      stopAutoLoop();
      return;
    }
    playLoopBtn.textContent = '⏸ Pause Loop';
    renderStage((activeStage + 1) % stages.length);
    loopTimer = setInterval(() => {
      renderStage((activeStage + 1) % stages.length);
    }, 2400);
  });

  renderStage(0);

  // 4. Interactive Demo Arcade
  const arcadeDemos = {
    demo09: {
      src: 'assets/videos/demo09_full_stack_s10001.mp4',
      poster: 'assets/images/poster_demo09.png',
      title: 'Full Closed-Loop Stack (Unseen Seed 10001)',
      desc: 'DeepSeek VLM + fine-tuned Grounding DINO + wrist ID gate + servo grasp retries.',
      badges: [
        { text: '8/8 Approach (0.0–0.5 cm)', cls: 'good' },
        { text: '7 Empty Drops Blocked', cls: 'yellow' },
        { text: 'Pear Packed · 0 Wrong', cls: 'good' }
      ]
    },
    demo08: {
      src: 'assets/videos/demo08_full_stack_s10000.mp4',
      poster: 'assets/images/poster_demo08.png',
      title: 'Fine-Tuned Vision + Wrist Gate (Unseen Seed 10000)',
      desc: 'YCB fine-tuned detector (65.7%) + wrist camera confirmation eliminated every approach stall.',
      badges: [
        { text: '7/7 Approach', cls: 'good' },
        { text: '7/7 Wrist Confirmed', cls: 'good' },
        { text: '4 Retries', cls: 'yellow' }
      ]
    },
    demo07: {
      src: 'assets/videos/demo07_deepseek_gated.mp4',
      poster: 'assets/images/poster_demo07.png',
      title: 'Live DeepSeek System 2 + Trajectory Overlay',
      desc: 'Live VLM planning with projected SmolVLA future trajectory points and hard safety gates.',
      badges: [
        { text: '4 Live VLM Calls', cls: 'yellow' },
        { text: '0 Empty Drops', cls: 'good' }
      ]
    },
    demo06: {
      src: 'assets/videos/demo06_gated_harness.mp4',
      poster: 'assets/images/poster_demo06.png',
      title: 'Hard Step-Gated Harness v2',
      desc: 'Blocks empty-handed basket transfers and retries automatically until servo confirms HOLDING.',
      badges: [
        { text: '3 Empty Drops Blocked', cls: 'yellow' },
        { text: '11 Auto Retries', cls: '' },
        { text: 'Delivered on Try 3', cls: 'good' }
      ]
    },
    demo01: {
      src: 'assets/videos/demo01_copyC_stepwise.mp4',
      poster: 'assets/images/poster_demo01.png',
      title: 'Step-by-Step Guided Policy (Copy C)',
      desc: 'Breaking the order into per-action steps immediately beat the single-prompt baseline.',
      badges: [
        { text: '1/4 Correct', cls: 'good' },
        { text: '0 Wrong Items', cls: 'good' }
      ]
    },
    demo03: {
      src: 'assets/videos/demo03_vla_alone.mp4',
      poster: 'assets/images/poster_demo03.png',
      title: 'Policy Alone Baseline (Copy A)',
      desc: 'SmolVLA running solo on an unseen scene with no VLM guidance or verification harness.',
      badges: [
        { text: '0/4 Packed', cls: '' },
        { text: 'Baseline Control', cls: '' }
      ]
    }
  };

  const arcadeTabs = document.querySelectorAll('.arcade-tab');
  const arcadeVideo = document.getElementById('arcade-video');
  const arcadeMeta = document.getElementById('arcade-meta');

  function renderArcade(key, autoplay = false) {
    const d = arcadeDemos[key];
    if (!d) return;

    arcadeVideo.pause();
    arcadeVideo.src = d.src;
    arcadeVideo.poster = d.poster;
    arcadeVideo.load();
    if (autoplay) arcadeVideo.play().catch(() => {});

    arcadeMeta.innerHTML = `
      <div class="arcade-copy">
        <h3>${d.title}</h3>
        <p>${d.desc}</p>
      </div>
      <div class="arcade-badges">
        ${d.badges.map((b) => `<span class="a-badge ${b.cls}">${b.text}</span>`).join('')}
      </div>
    `;
  }

  arcadeTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      arcadeTabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      renderArcade(tab.dataset.demo, true);
    });
  });

  renderArcade('demo09', false);

  // 5. Collapsible Full Project Summary Drawer
  const abstractToggle = document.getElementById('abstract-toggle');
  const abstractDrawer = document.getElementById('abstract-drawer');

  abstractToggle.addEventListener('click', () => {
    const isOpen = abstractDrawer.classList.toggle('open');
    abstractToggle.setAttribute('aria-expanded', String(isOpen));
    abstractToggle.textContent = isOpen
      ? 'Hide Full Project Summary ↑'
      : 'Read Full Project Summary ↓';
  });
})();
