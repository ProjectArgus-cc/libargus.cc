plugins {
    `java-library`
}

base {
    archivesName.set("libargus-doctest-harness")
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(providers.gradleProperty("testJdk").orElse("22").get()))
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(17)
}

dependencies {
    api(project(":libargus-test-fixtures"))
}
