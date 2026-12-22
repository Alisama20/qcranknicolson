# Changelog

This project follows [Semantic Versioning](https://semver.org).

## [0.1.0] - 2026-12-22

### Added

- `evolve`, the Crank-Nicolson method for one particle on a line, with open or closed ends. Open ends let waves out without reflection.
- `Hamiltonian`, with potentials that depend on time and masses that depend on position, and `Layers` for barriers and heterostructures.
- `scattering` and `scattering_state`: transmission, reflection and state of a plane wave for any potential.
- `first_detection`: a particle under repeated measurements of its position.
- `gaussian_packet`.

### Fixed

- The transmission of a packet agrees with the exact result (#1). The first version of the code had four points per wavelength and walls that reflected the packet.
- The probability of detection counts particles instead of measurements (#2).

[0.1.0]: https://github.com/Alisama20/qcranknicolson/releases/tag/v0.1.0
