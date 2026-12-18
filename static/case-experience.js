function hasModifier(event) {
  return event.altKey || event.ctrlKey || event.metaKey || event.shiftKey;
}

function isPlainClick(event) {
  return !event.defaultPrevented && event.button === 0 && !hasModifier(event);
}

function enhanceWalkthrough(walkthrough) {
  const tablist = walkthrough.querySelector('[data-case-tabs]');
  if (!tablist) return;

  const tabs = [...tablist.querySelectorAll('[data-case-tab]')];
  const panels = [...walkthrough.querySelectorAll('[data-case-scene]')];
  const panelsByHash = new Map(panels.map((panel) => [`#${panel.id}`, panel]));
  const scenes = tabs.map((tab) => ({ tab, panel: panelsByHash.get(tab.hash) }));
  if (tabs.length < 2 || tabs.length !== panels.length || scenes.some(({ panel }) => !panel)
    || new Set(scenes.map(({ panel }) => panel)).size !== panels.length) return;

  const controls = walkthrough.querySelector('[data-case-controls]');
  const previous = walkthrough.querySelector('[data-case-previous]');
  const next = walkthrough.querySelector('[data-case-next]');
  const position = walkthrough.querySelector('[data-case-position]');
  let selectedIndex = -1;

  function linkedScene() {
    const fragment = window.location.hash.slice(1);
    let target;
    try {
      target = document.getElementById(decodeURIComponent(fragment));
    } catch {
      return { index: -1 };
    }
    return { target, index: target ? scenes.findIndex(({ panel }) => panel.contains(target)) : -1 };
  }

  function selectScene(index, updateFragment = false) {
    if (index < 0 || index >= scenes.length || index === selectedIndex) return;

    selectedIndex = index;
    scenes.forEach(({ tab, panel }, sceneIndex) => {
      const selected = sceneIndex === index;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panel.hidden = !selected;
    });
    previous?.setAttribute('aria-disabled', String(index === 0));
    next?.setAttribute('aria-disabled', String(index === scenes.length - 1));
    if (position) position.textContent = `${index + 1} of ${scenes.length}`;

    if (updateFragment && (!window.location.hash || panelsByHash.has(window.location.hash))) {
      window.history.replaceState(window.history.state, '', scenes[index].tab.hash);
    }
  }

  tablist.setAttribute('role', 'tablist');
  if (!tablist.hasAttribute('aria-label') && !tablist.hasAttribute('aria-labelledby')) {
    tablist.setAttribute('aria-label', 'Case walkthrough');
  }

  scenes.forEach(({ tab, panel }, index) => {
    if (!tab.id) tab.id = `${panel.id}-tab`;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;

    tab.addEventListener('click', (event) => {
      if (!isPlainClick(event)) return;
      event.preventDefault();
      selectScene(index, true);
    });

    tab.addEventListener('keydown', (event) => {
      if (hasModifier(event)) return;

      let destination;
      switch (event.key) {
        case 'ArrowLeft': destination = (index + scenes.length - 1) % scenes.length; break;
        case 'ArrowRight': destination = (index + 1) % scenes.length; break;
        case 'Home': destination = 0; break;
        case 'End': destination = scenes.length - 1; break;
        case ' ': destination = index; break;
        default: return;
      }

      event.preventDefault();
      selectScene(destination, true);
      scenes[destination].tab.focus();
    });
  });

  function stepBy(offset) {
    const destination = selectedIndex + offset;
    const scene = scenes[destination];
    if (!scene) return;

    selectScene(destination, true);
    scene.panel.focus({ preventScroll: true });
    scene.panel.scrollIntoView({ block: 'start' });
  }

  previous?.addEventListener('click', () => stepBy(-1));
  next?.addEventListener('click', () => stepBy(1));
  if (previous) previous.hidden = false;
  if (next) next.hidden = false;
  if (controls) controls.hidden = false;

  window.addEventListener('hashchange', () => {
    const { index, target } = linkedScene();
    if (index < 0 || index === selectedIndex) return;
    selectScene(index);
    target.scrollIntoView();
  });

  selectScene(Math.max(linkedScene().index, 0));
  walkthrough.setAttribute('data-case-enhanced', '');
}

function enhanceImageDialog(dialog) {
  const image = dialog.querySelector('[data-case-dialog-image]');
  const caption = dialog.querySelector('[data-case-dialog-caption]');
  const close = dialog.querySelector('[data-case-dialog-close]');
  if (typeof dialog.showModal !== 'function' || !image || !caption || !close) return;

  let opener;

  for (const trigger of document.querySelectorAll('[data-case-zoom]')) {
    trigger.setAttribute('aria-haspopup', 'dialog');
    trigger.addEventListener('click', (event) => {
      if (!isPlainClick(event) || dialog.open) return;

      dialog.showModal();
      event.preventDefault();
      opener = trigger;
      image.src = trigger.href;
      image.alt = trigger.querySelector('img')?.alt || '';
      caption.textContent = trigger.dataset.caption || '';
      caption.hidden = !caption.textContent;
      close.focus();
    });
  }

  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => {
    image.removeAttribute('src');
    if (opener?.isConnected) opener.focus({ preventScroll: true });
    opener = undefined;
  });
}

const caseWalkthrough = document.querySelector('[data-case-walkthrough]');
const caseImageDialog = document.querySelector('[data-case-dialog]');
if (caseWalkthrough) enhanceWalkthrough(caseWalkthrough);
if (caseImageDialog) enhanceImageDialog(caseImageDialog);
