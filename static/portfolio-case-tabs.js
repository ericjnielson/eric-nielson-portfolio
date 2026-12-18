for (const story of document.querySelectorAll('[data-case-steps]')) {
  const controls = story.querySelector('[data-case-tabs]');
  const tabs = [...controls.querySelectorAll('[data-step-tab]')];
  const panels = [...story.querySelectorAll('[data-step-panel]')];

  function activate(index) {
    tabs.forEach((tab, position) => {
      const selected = position === index;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panels[position].hidden = !selected;
    });
  }

  const keyOffset = { ArrowRight: 1, ArrowLeft: -1 };
  controls.setAttribute('role', 'tablist');
  tabs.forEach((tab, index) => {
    tab.setAttribute('role', 'tab');
    panels[index].setAttribute('role', 'tabpanel');
    panels[index].setAttribute('aria-labelledby', tab.id);
    panels[index].tabIndex = 0;
    tab.addEventListener('click', () => activate(index));
    tab.addEventListener('keydown', (event) => {
      let next;
      if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = tabs.length - 1;
      else if (event.key in keyOffset) next = (index + keyOffset[event.key] + tabs.length) % tabs.length;
      else return;
      event.preventDefault();
      activate(next);
      tabs[next].focus();
    });
  });

  activate(0);
  story.classList.add('enhanced');
}
