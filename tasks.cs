#!/usr/bin/env dotnet
// Cross-platform task runner (file-based app). Avoids shell quoting differences between
// pwsh/cmd/sh by passing arguments directly to the child process.
//
// Usage: dotnet run tasks.cs -- <task> [extra args...]
//        dotnet run tasks.cs -- list

using System.Diagnostics;

const string GenRefText =
	"Unfortunately, given the connection of the alloy with the Overlord's Edict of Storms, "
	+ "the blood will need to come from a ruler. Royal blood. Enough to fill a tub. "
	+ "And what with Kyros' forces reaping the Tiers of their rulers, it's a component in short supply.";

var tasks = new Dictionary<string, (string Description, string[] Args)>(
	StringComparer.OrdinalIgnoreCase
)
{
	["genref"] = (
		"Generate reference audio with a fixed seed",
		[
			"run",
			"--project",
			"PocketTTSNet.Cli",
			"--",
			"generate",
			"--text",
			GenRefText,
			"--voice",
			"reference_sample.wav",
			"--seed",
			"42",
		]
	),
	["test"] = ("Run unit tests", ["test"]),
	["bench"] = (
		"Run all benchmarks (Release)",
		["run", "--project", "PocketTTSNet.Benchmarks", "-c", "Release", "--", "-f", "*"]
	),
	["api"] = (
		"Run the API server (Release)",
		["run", "--project", "PocketTTSNet.Api", "-c", "Release"]
	),
	["format"] = ("Format code with CSharpier", ["tool", "run", "csharpier", "format", "."]),
};

if (args.Length == 0 || args[0] is "list" or "-h" or "--help")
{
	Console.WriteLine("Usage: dotnet run tasks.cs -- <task> [extra args...]\n\nTasks:");
	foreach (var (name, (description, _)) in tasks)
		Console.WriteLine($"  {name, -8} {description}");
	return args.Length == 0 ? 1 : 0;
}

if (!tasks.TryGetValue(args[0], out var task))
{
	Console.Error.WriteLine(
		$"Unknown task '{args[0]}'. Run 'dotnet run tasks.cs -- list' to see tasks."
	);
	return 1;
}

var psi = new ProcessStartInfo("dotnet")
{
	WorkingDirectory = FindRepoRoot(),
	UseShellExecute = false,
};
foreach (var arg in task.Args.Concat(args.Skip(1)))
	psi.ArgumentList.Add(arg);

// Let the child handle Ctrl+C (it receives the signal too); just wait for it to exit.
Console.CancelKeyPress += (_, e) => e.Cancel = true;

using var process = Process.Start(psi)!;
process.WaitForExit();
return process.ExitCode;

static string FindRepoRoot()
{
	if (AppContext.GetData("EntryPointFileDirectoryPath") is string dir && Directory.Exists(dir))
		return dir;

	for (var d = new DirectoryInfo(Environment.CurrentDirectory); d is not null; d = d.Parent)
	{
		if (File.Exists(Path.Combine(d.FullName, "PocketTTSNet.slnx")))
			return d.FullName;
	}

	return Environment.CurrentDirectory;
}
