# Build definitions for the docker images of this repository.
#
#   docker buildx bake                     # full image with all backends
#   docker buildx bake mfem                # a single backend (dolfinx, firedrake, mfem, julia)
#   docker buildx bake all                 # every component image + the full image
#   BUILD_NP=8 docker buildx bake          # number of parallel jobs used by each compilation
#
# The components are independent and are built in parallel, so the peak number
# of processes is roughly (number of components) x BUILD_NP.

variable "BUILD_NP" {
  default = "4"
}

# Registry cache (used in CI), e.g. CACHE_REF=ghcr.io/owner/image:buildcache-amd64
# gives one cache image per target: ghcr.io/owner/image:buildcache-amd64-<target>.
# Empty (default): no registry cache.
variable "CACHE_REF" {
  default = ""
}

function "cache_from" {
  params = [name]
  result = CACHE_REF == "" ? [] : ["type=registry,ref=${CACHE_REF}-${name}"]
}

function "cache_to" {
  params = [name]
  result = CACHE_REF == "" ? [] : ["type=registry,ref=${CACHE_REF}-${name},mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true"]
}

group "default" {
  targets = ["full"]
}

group "all" {
  targets = ["dolfinx", "firedrake", "mfem", "julia", "full"]
}

target "_common" {
  context = "."
  args = {
    BUILD_NP = "${BUILD_NP}"
  }
}

# Overwritten by docker/metadata-action in CI (tags and labels)
target "docker-metadata-action" {}

target "base" {
  cache-from = cache_from("base")
  cache-to   = cache_to("base")
  inherits   = ["_common"]
  dockerfile = "docker/Dockerfile.base"
}

target "dolfinx" {
  cache-from = cache_from("dolfinx")
  cache-to   = cache_to("dolfinx")
  inherits   = ["_common"]
  dockerfile = "docker/Dockerfile.dolfinx"
  contexts   = { base = "target:base" }
  tags       = ["proximalgalerkin:dolfinx"]
}

target "firedrake" {
  cache-from = cache_from("firedrake")
  cache-to   = cache_to("firedrake")
  inherits   = ["_common"]
  dockerfile = "docker/Dockerfile.firedrake"
  contexts   = { base = "target:base" }
  tags       = ["proximalgalerkin:firedrake"]
}

target "mfem" {
  cache-from = cache_from("mfem")
  cache-to   = cache_to("mfem")
  inherits   = ["_common"]
  dockerfile = "docker/Dockerfile.mfem"
  contexts   = { base = "target:base" }
  tags       = ["proximalgalerkin:mfem"]
}

target "julia" {
  cache-from = cache_from("julia")
  cache-to   = cache_to("julia")
  inherits   = ["_common"]
  dockerfile = "docker/Dockerfile.julia"
  contexts   = { base = "target:base" }
  tags       = ["proximalgalerkin:julia"]
}

target "full" {
  cache-from = cache_from("full")
  cache-to   = cache_to("full")
  inherits   = ["_common", "docker-metadata-action"]
  dockerfile = "docker/Dockerfile"
  contexts = {
    dolfinx   = "target:dolfinx"
    firedrake = "target:firedrake"
    mfem      = "target:mfem"
    julia     = "target:julia"
  }
  tags = ["proximalgalerkin:latest"]
}
