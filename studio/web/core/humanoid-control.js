// Walking control for the simulated G1. The official validated locomotion controller is not installed.
// Until it is, the robot is driven by a body slide (core/base-drive.js): no legs move and nothing balances it.
// The organisers' controller goes in `officialController` once its package, interface and joint mapping are supplied.
// Do not write a replacement walking controller here: that would not be the validated controller.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const officialController = null; // filled in only from the organisers' package, never guessed
  const status = () => (officialController
    ? 'Walking: official controller'
    : 'Walking controller not installed · body slide only (no legs, no balance)');

  CR.humanoidControl = { officialController, locomotionReady: officialController !== null, status };
  if (typeof module !== 'undefined') module.exports = CR;
})();
