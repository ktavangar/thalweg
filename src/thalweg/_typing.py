"""Type aliases used in thalweg."""

#: A coordinate name: a string such as ``"phi1"``, or a tuple of names such as
#: ``("phi1", "phi2")`` for coordinates that are modeled jointly.
CoordinateName = str | tuple[str, str]
