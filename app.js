/* ==========================================================================
   CARINE — Intuitive Interactive Controls & Aligned Visuals
   ========================================================================== */

(function () {
  // 1. Hero Mode Switch + Clickable Order Toys Linked to Real Unseen Scenes
  const heroModes = {
    guided: {
      src: 'assets/videos/demo09_full_stack_s10001.mp4',
      poster: 'assets/images/poster_demo09.png',
      pill: 'Pear Packed · 8/8 Gates · 0 Empty Drops',
      isBaseline: false,
      caption:
        '<strong>Unseen seed 10001:</strong> Async VLM plans each step, wrist critic verifies the pear, and servo checks retry missed grasps automatically.'
    },
    seed10000: {
      src: 'assets/videos/demo08_full_stack_s10000.mp4',
      poster: 'assets/images/poster_demo08.png',
      pill: '7/7 Approach · 7/7 Wrist ID · 4 Retries',
      isBaseline: false,
      caption:
        '<strong>Unseen seed 10000:</strong> Fine-tuned Grounding DINO + wrist identity critic align smoothly over padlock, clamp, foam brick, and peach.'
    },
    alone: {
      src: 'assets/videos/demo03_vla_alone.mp4',
      poster: 'assets/images/poster_demo03.png',
      pill: '0/4 Packed · No VLM · No Critic',
      isBaseline: true,
      caption:
        '<strong>Policy alone (seed 10000):</strong> Without async VLM planning or critic checks, the early SmolVLA policy stalls before completing the order.'
    }
  };

  const modeBtns = document.querySelectorAll('.mode-btn');
  const heroVideo = document.getElementById('hero-video');
  const heroPill = document.getElementById('hero-pill');
  const heroCaption = document.getElementById('hero-caption');
  const toyChips = document.querySelectorAll('.toy-chip');
  const toyHint = document.getElementById('toy-hint');

  function setHeroMode(modeKey, autoplay = true) {
    const m = heroModes[modeKey];
    if (!m) return;

    modeBtns.forEach((b) => {
      const active = b.dataset.mode === modeKey;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });

    heroVideo.pause();
    heroVideo.src = m.src;
    heroVideo.poster = m.poster;
    heroVideo.load();
    if (autoplay) heroVideo.play().catch(() => {});

    heroPill.textContent = m.pill;
    heroPill.classList.toggle('baseline', m.isBaseline);
    heroCaption.innerHTML = m.caption;
  }

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => setHeroMode(btn.dataset.mode, true));
  });

  toyChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      toyChips.forEach((c) => c.classList.remove('packed'));
      chip.classList.add('packed');
      toyHint.textContent = `Showing: ${chip.dataset.label}`;
      setHeroMode(chip.dataset.seed, true);
    });
  });

  // 2. Part 1 — Async VLA & SmolVLA Deck
  const vlaViews = {
    async: {
      img: 'assets/images/async_vla_smolvla.png',
      alt: 'InteractVLA diagram: System 2 DeepSeek picks the next step every 5 seconds, System 1 SmolVLA turns the step into joint angles',
      title: 'Async System 2 + SmolVLA',
      desc: 'DeepSeek watches the scene every few seconds to pick the next step while SmolVLA streams smooth 6-DoF joint actions at 30 FPS.',
      chips: ['DeepSeek (System 2)', 'SmolVLA 450M (System 1)', '20-Step Chunks', 'Async Loop']
    },
    train: {
      img: 'assets/images/stage1_build_train.png',
      alt: 'System 3 builds the MuJoCo simulator and System 1 SmolVLA learns from 125 runs and 192k frames on GPU',
      title: 'System 3 Builds the Sim & Trains SmolVLA',
      desc: 'Large AI models write the MuJoCo scene and teacher script, synthesize 192k frames on GPU, and fine-tune SmolVLA in two stages.',
      chips: ['scene.xml + teacher.py', '192k Frames', 'GPU EGL 1,744 FPS', '2-Stage Training']
    },
    loss: {
      img: 'assets/images/training_loss_stages.png',
      alt: 'Training loss curves for Stage 1 frozen language (0.339 to 0.008) and Stage 2 unfrozen language (0.357 to 0.066)',
      title: 'Stage 1 Learns Moves → Stage 2 Unlocks Language',
      desc: 'Stage 1 nailed smooth motion (loss 0.008), and unfreezing the VLM in Stage 2 unlocked named-object grounding in under 1 epoch.',
      chips: ['Stage 1: 0.339 → 0.008', 'Stage 2: 0.357 → 0.066', '306M Trainable']
    }
  };

  const vlaTabs = document.querySelectorAll('[data-vla]');
  const vlaShowcase = document.getElementById('vla-showcase');

  function renderVla(key) {
    const v = vlaViews[key];
    if (!v) return;
    vlaShowcase.innerHTML = `
      <div class="diagram-frame">
        <img src="${v.img}" alt="${v.alt}" />
      </div>
      <div class="diagram-caption-bar">
        <div>
          <h3>${v.title}</h3>
          <p>${v.desc}</p>
        </div>
        <div class="chip-row">
          ${v.chips.map((c) => `<span class="mini-chip">${c}</span>`).join('')}
        </div>
      </div>
    `;
  }

  vlaTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      vlaTabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      renderVla(tab.dataset.vla);
    });
  });

  renderVla('async');

  // 3. Part 2 — Critic & Harness Diagrams + 3-Gate Interactive Playground
  const harnessViews = {
    compare: {
      img: 'assets/images/critic_harness_compare.png',
      alt: 'Comparison of VLA alone, Code alone, and InteractVLA where VLA moves smoothly and System 2 code steers with small capped pulls',
      title: 'Smooth Learned Motion + Visual Steering',
      desc: 'SmolVLA handles fluid trajectories while Grounding DINO + small capped pulls keep the arm right on target—no hand-written motion scripts.',
      chips: ['Smooth VLA Motion', 'Small Capped Pulls', 'Grounding DINO Box']
    },
    loop: {
      img: 'assets/images/stage2_watch_recover.png',
      alt: 'VLA without plan versus Agentic Harness where LLM plans, checks the result, and retries or advances',
      title: 'Plan → Act → Check → Retry',
      desc: 'Instead of blind open-loop execution, the harness verifies every step and loops back automatically whenever a pick misses.',
      chips: ['Checks Every Step', 'Auto Recovery', 'Zero Privileged Poses']
    }
  };

  const harnessTabs = document.querySelectorAll('[data-harness]');
  const harnessShowcase = document.getElementById('harness-showcase');

  function renderHarness(key) {
    const h = harnessViews[key];
    if (!h) return;
    harnessShowcase.innerHTML = `
      <div class="diagram-frame">
        <img src="${h.img}" alt="${h.alt}" />
      </div>
      <div class="diagram-caption-bar">
        <div>
          <h3>${h.title}</h3>
          <p>${h.desc}</p>
        </div>
        <div class="chip-row">
          ${h.chips.map((c) => `<span class="mini-chip">${c}</span>`).join('')}
        </div>
      </div>
    `;
  }

  harnessTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      harnessTabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      renderHarness(tab.dataset.harness);
    });
  });

  renderHarness('compare');

  // Interactive 3-Gate Critic Preview
  const gateViews = {
    approach: {
      img: 'assets/images/poster_demo07.png',
      alt: 'Approach gate aligning gripper over peach using overhead and wrist cameras',
      title: 'Gate 01 · Approach Critic',
      desc: 'Blocks descent whenever the gripper is more than 3.5 cm off target, then smoothly guides it into the 0.0–0.5 cm zone.',
      log: 'GATE: PASS — XY error = 0.2 cm (threshold ≤ 3.5 cm) → descent allowed'
    },
    wrist: {
      img: 'assets/images/poster_demo08.png',
      alt: 'Wrist camera confirming target peach identity inside cyan bounding box',
      title: 'Gate 02 · Wrist Identity Critic',
      desc: 'Before closing the gripper, the wrist camera confirms the named object is centered directly beneath the jaws.',
      log: 'GATE: PASS — wrist confirmed peach (score=0.40, off=0.25) → grasp allowed'
    },
    servo: {
      img: 'assets/images/poster_demo06.png',
      alt: 'Servo grasp gate checking gripper holding state during transit to box',
      title: 'Gate 03 · Servo Grasp Critic',
      desc: 'Reads only gripper command vs. actual gap and load (OPEN / EMPTY_CLOSED / HOLDING / DROPPED) to block empty basket trips.',
      log: 'GATE: BLOCKED_NO_GRASP (×7) → auto-retry → PASS: servo HOLDING → transfer ON'
    }
  };

  const gateCards = document.querySelectorAll('.gate-card');
  const gatePreview = document.getElementById('gate-preview');

  function renderGate(key) {
    const g = gateViews[key];
    if (!g) return;
    gatePreview.innerHTML = `
      <img src="${g.img}" alt="${g.alt}" />
      <div>
        <h4 style="color:#fff; font-size:1.15rem; margin-bottom:6px;">${g.title}</h4>
        <p style="color:#9ca3af; font-size:0.9rem; margin:0;">${g.desc}</p>
        <div class="gate-log">${g.log}</div>
      </div>
    `;
  }

  gateCards.forEach((card) => {
    card.addEventListener('click', () => {
      gateCards.forEach((c) => {
        c.classList.remove('active');
        c.setAttribute('aria-selected', 'false');
      });
      card.classList.add('active');
      card.setAttribute('aria-selected', 'true');
      renderGate(card.dataset.gate);
    });
  });

  renderGate('approach');

  // 4. Part 3 — Interactive Self-Evolution Rising Success Curve
  const evoRounds = [
    {
      x: 55, y: 190, pct: '0%',
      badge: 'ROUND 1 · BASELINE (FROZEN VLM)',
      title: 'Policy Alone — Smooth Moves, No Grounding',
      desc: 'SmolVLA learns motor primitives (10/10 transfer/release) but freezes language—scoring 0/4 on unseen order packing.',
      upgrades: ['SmolVLA Stage 1', 'Frozen VLM', '0/4 Unseen Order']
    },
    {
      x: 148, y: 158, pct: '25%',
      badge: 'ROUND 2 · SYSTEM 3 UPGRADE: MODELS & DATA',
      title: 'Unfreezing VLM + Copy C Decomposition',
      desc: 'System 3 mixes A/B/C prompts and unfreezes 306M VLM weights—named-object approach jumps immediately and Copy C packs 1/4.',
      upgrades: ['VLM Unfrozen', '101k Mixed Frames', '1/4 Stepwise Packed']
    },
    {
      x: 241, y: 114, pct: '55%',
      badge: 'ROUND 3 · SYSTEM 3 UPGRADE: HARNESS CRITIC',
      title: 'Adding Live DeepSeek VLM + Servo Grasp Gate',
      desc: 'System 2 plans steps live and ServoGraspChecker blocks empty basket drops—turning missed grasps into automatic retries.',
      upgrades: ['DeepSeek System 2', 'Servo Grasp Critic', '0 Empty Drops']
    },
    {
      x: 334, y: 62, pct: '85%',
      badge: 'ROUND 4 · SYSTEM 3 UPGRADE: PERCEPTION & WRIST GATE',
      title: 'Fine-Tuned Vision + Wrist Critic (Current Sim Best)',
      desc: '3-epoch fine-tuned Grounding DINO (65.7%) + wrist ID gate hits 8/8 approach & wrist passes (0.0–0.5 cm) and packs cleanly on unseen seed 10001.',
      upgrades: ['8/8 Approach & Wrist ID', '7 Auto Retries', 'Pear Packed · 0 Wrong']
    },
    {
      x: 425, y: 32, pct: '95%+',
      badge: 'ROUND 5 · NEXT DEPLOYMENT: REAL SO-101 ARM',
      title: 'Physical Transfer & Deployment-to-Deployment Rise',
      desc: 'Every physical run feeds back to System 3 to expand data, refine models, and tighten harness checks—pushing real-world success higher each round.',
      upgrades: ['Real SO-101 Arm', 'Zero Sim Cheats', 'Continuous Loop']
    }
  ];

  const evoSlider = document.getElementById('evo-slider');
  const evoActivePath = document.getElementById('evo-active-path');
  const evoDot = document.getElementById('evo-dot');
  const evoDotRing = document.getElementById('evo-dot-ring');
  const evoDotLabel = document.getElementById('evo-dot-label');
  const evoInfo = document.getElementById('evo-info');
  const evoTickBtns = document.querySelectorAll('#evo-ticks button');
  const evoPlayBtn = document.getElementById('evo-play-btn');
  let evoTimer = null;

  function renderEvo(idx) {
    const r = evoRounds[idx];
    if (!r) return;

    evoSlider.value = idx;
    evoTickBtns.forEach((b, i) => b.classList.toggle('active', i === idx));

    const pts = evoRounds.slice(0, idx + 1).map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
    evoActivePath.setAttribute('d', pts);
    evoDot.setAttribute('cx', r.x);
    evoDot.setAttribute('cy', r.y);
    evoDotRing.setAttribute('cx', r.x);
    evoDotRing.setAttribute('cy', r.y);
    evoDotLabel.setAttribute('x', r.x);
    evoDotLabel.setAttribute('y', r.y - 16);
    evoDotLabel.textContent = r.pct;

    evoInfo.innerHTML = `
      <span class="evo-round-badge">${r.badge}</span>
      <h3>${r.title}</h3>
      <p>${r.desc}</p>
      <div class="chip-row">
        ${r.upgrades.map((u) => `<span class="mini-chip">${u}</span>`).join('')}
      </div>
    `;
  }

  function stopEvo() {
    if (evoTimer) {
      clearInterval(evoTimer);
      evoTimer = null;
      evoPlayBtn.textContent = '▶ Evolve Through Rounds';
    }
  }

  evoSlider.addEventListener('input', (e) => {
    stopEvo();
    renderEvo(Number(e.target.value));
  });

  evoTickBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      stopEvo();
      renderEvo(Number(btn.dataset.round));
    });
  });

  evoPlayBtn.addEventListener('click', () => {
    if (evoTimer) {
      stopEvo();
      return;
    }
    evoPlayBtn.textContent = '⏸ Pause Evolution';
    let cur = 0;
    renderEvo(cur);
    evoTimer = setInterval(() => {
      cur = (cur + 1) % evoRounds.length;
      renderEvo(cur);
    }, 1800);
  });

  renderEvo(3);

  // 5. Part 4 — Everything Together (6-Step Progression Arcade)
  const arcadeDemos = {
    demo03: {
      src: 'assets/videos/demo03_vla_alone.mp4',
      poster: 'assets/images/poster_demo03.png',
      title: 'Step 1 · Policy Alone (Baseline)',
      desc: 'SmolVLA given the full order at once with no VLM guidance or critic harness.',
      badges: [{ text: '0/4 Packed', cls: '' }, { text: 'Unseen Seed 10000', cls: '' }]
    },
    demo01: {
      src: 'assets/videos/demo01_copyC_stepwise.mp4',
      poster: 'assets/images/poster_demo01.png',
      title: 'Step 2 · Stepwise Subtasks (Copy C)',
      desc: 'Decomposing the order into per-action steps immediately beats the solo baseline.',
      badges: [{ text: '1/4 Correct', cls: 'good' }, { text: '0 Wrong', cls: 'good' }]
    },
    demo06: {
      src: 'assets/videos/demo06_gated_harness.mp4',
      poster: 'assets/images/poster_demo06.png',
      title: 'Step 3 · Hard Grasp Critic Harness',
      desc: 'ServoGraspChecker blocks empty transfers and retries automatically until HOLDING.',
      badges: [{ text: '3 Empty Drops Blocked', cls: 'yellow' }, { text: '11 Retries', cls: '' }]
    },
    demo07: {
      src: 'assets/videos/demo07_deepseek_gated.mp4',
      poster: 'assets/images/poster_demo07.png',
      title: 'Step 4 · Live Async DeepSeek VLM',
      desc: 'DeepSeek plans live subtasks from camera views with SmolVLA trajectory overlays.',
      badges: [{ text: '4 Live VLM Calls', cls: 'yellow' }, { text: '0 Empty Drops', cls: 'good' }]
    },
    demo08: {
      src: 'assets/videos/demo08_full_stack_s10000.mp4',
      poster: 'assets/images/poster_demo08.png',
      title: 'Step 5 · Fine-Tuned Vision + Wrist Critic',
      desc: 'YCB-tuned Grounding DINO + wrist confirmation eliminates every approach stall.',
      badges: [{ text: '7/7 Approach', cls: 'good' }, { text: '7/7 Wrist ID', cls: 'good' }]
    },
    demo09: {
      src: 'assets/videos/demo09_full_stack_s10001.mp4',
      poster: 'assets/images/poster_demo09.png',
      title: 'Step 6 · Everything Together (Unseen Seed 10001)',
      desc: 'Async DeepSeek VLM + SmolVLA + fine-tuned vision + wrist & servo critics running closed-loop.',
      badges: [
        { text: '8/8 Approach (0.0–0.5 cm)', cls: 'good' },
        { text: '7 Empty Drops Blocked', cls: 'yellow' },
        { text: 'Pear Packed · 0 Wrong', cls: 'good' }
      ]
    }
  };

  const stepBtns = document.querySelectorAll('.step-btn');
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

  stepBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      stepBtns.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      renderArcade(btn.dataset.demo, true);
    });
  });

  renderArcade('demo09', false);

  // 6. Collapsible Full Project Summary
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
