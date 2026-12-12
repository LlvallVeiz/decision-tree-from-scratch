#!/bin/sh
# Compile and run the hand-checked tests with plain javac/java.
# No Maven/Gradle/JUnit needed -- only a JDK (javac + java on PATH).
set -eu
cd "$(dirname "$0")"
mkdir -p out
javac -d out $(find src -name '*.java')
java -cp out neuron.tree.DecisionTreeTest
