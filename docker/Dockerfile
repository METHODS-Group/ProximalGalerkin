# syntax=docker/dockerfile:1
# Full image with all backends (DOLFINx, Firedrake, MFEM, Julia).
#
# This file is NOT meant to be built with `docker build` directly: the build
# contexts `dolfinx`, `firedrake`, `mfem` and `julia` are the component images
# defined in docker/Dockerfile.<component>, and are provided by
# `docker buildx bake` (see docker-bake.hcl in the root of the repository):
#
#     docker buildx bake            # builds the full image
#     BUILD_NP=8 docker buildx bake # with 8 parallel build jobs per component
#
FROM dolfinx AS full
ARG TARGETPLATFORM

# Firedrake virtual environment (incl. its PETSc)
ENV FIREDRAKE_PYTHON=/firedrake-env
COPY --from=firedrake /firedrake-env /firedrake-env

# MFEM, hypre and metis
COPY --from=mfem /root/LVPP /root/LVPP

# Julia and installed packages
COPY --from=julia /root/.juliaup /root/.juliaup
COPY --from=julia /root/.julia /root/.julia
ENV PATH=/root/.juliaup/bin:$PATH

# Scripts for switching between the DOLFINx and Firedrake environments
ADD docker/firedrake-mode /usr/local/bin/firedrake-mode
ADD docker/dolfinx-mode /usr/local/bin/dolfinx-mode
RUN chmod +x /usr/local/bin/firedrake-mode /usr/local/bin/dolfinx-mode

# Add all examples in repository
WORKDIR /root/LVPP
ADD . .

# Install the Python dependencies of the examples in the DOLFINx environment
# netgen-mesher does not have a linux/arm build
ENV PATH=/dolfinx-env/bin:$PATH
RUN if [ "$TARGETPLATFORM" = "linux/arm64" ]; \
    then python3 -m pip install -e .[obstacle,signorini,eikonal,monge_ampere] --no-build-isolation; \
    elif [ "$TARGETPLATFORM" = "linux/amd64" ]; \
    then python3 -m pip install -e .[examples] --no-build-isolation  ; \
    else echo "Unknown TARGETPLATFORM: ${TARGETPLATFORM}, it should be either 'linux/amd64' or 'linux/arm64'"; \
    fi
ENV OMP_NUM_THREADS=1
