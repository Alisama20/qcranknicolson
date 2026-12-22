# Changelog

This project follows [Semantic Versioning](https://semver.org).

## [Unreleased]

### Added

- `evolve`, the Crank-Nicolson method for one particle on a line, with open or closed ends. Open ends let waves out without reflection.
- `Hamiltonian`, with potentials that depend on time and masses that depend on position, and `Layers` for barriers and heterostructures.
- `scattering` and `scattering_state`: transmission, reflection and state of a plane wave for any potential.
- `gaussian_packet`.

### Fixed

- The transmission of a packet agrees with the exact result (#1). The first version of the code had four points per wavelength and walls that reflected the packet.
