using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Windows.Forms;

namespace PartReadingLive
{
    static class Program
    {
        const string Url = "http://127.0.0.1:8765/";

        static void AddProducerPath(ProcessStartInfo start, string app)
        {
            var producer = Path.Combine(app, "runtime", "Lib", "site-packages", "neoapi");
            if (!Directory.Exists(producer)) return;
            var current = start.EnvironmentVariables["GENICAM_GENTL64_PATH"];
            start.EnvironmentVariables["GENICAM_GENTL64_PATH"] = string.IsNullOrEmpty(current)
                ? producer
                : producer + Path.PathSeparator + current;
        }

        [STAThread]
        static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Host());
        }

        sealed class Host : Form
        {
            readonly Label message = new Label();
            readonly Button quit = new Button();
            Process server;
            bool startedByUs;

            public Host()
            {
                Text = "Part reading live";
                FormBorderStyle = FormBorderStyle.FixedDialog;
                MaximizeBox = false;
                MinimizeBox = true;
                StartPosition = FormStartPosition.CenterScreen;
                ClientSize = new System.Drawing.Size(420, 140);
                Font = new System.Drawing.Font("Segoe UI", 10f);

                message.SetBounds(16, 16, 388, 60);
                message.Text = "Starting the reader…";
                Controls.Add(message);

                quit.Text = "Quit";
                quit.SetBounds(300, 92, 100, 32);
                quit.Enabled = false;
                quit.Click += delegate { Close(); };
                Controls.Add(quit);

                Shown += delegate { BeginStart(); };
                FormClosing += delegate { StopServer(); };
            }

            void BeginStart()
            {
                var worker = new System.ComponentModel.BackgroundWorker();
                worker.DoWork += delegate { StartAndWait(); };
                worker.RunWorkerCompleted += delegate(object sender, System.ComponentModel.RunWorkerCompletedEventArgs e)
                {
                    if (IsDisposed) return;
                    if (e.Error != null || (e.Result is bool && (bool)e.Result == false))
                    {
                        message.Text = "The reader did not start. Keep the live bench next to the runtime.";
                        quit.Enabled = true;
                        return;
                    }
                    OpenWindow();
                    message.Text = startedByUs
                        ? "The bench is open. Quit stops the reader."
                        : "The bench is open.";
                    quit.Enabled = true;
                };
                worker.RunWorkerAsync();
            }

            void StartAndWait()
            {
                if (Healthy()) return;
                var app = Path.GetDirectoryName(Application.ExecutablePath);
                var python = Path.Combine(app, "runtime", "python.exe");
                var script = Path.Combine(app, "scripts", "ocr_ui.py");
                if (!File.Exists(python) || !File.Exists(script))
                {
                    throw new InvalidOperationException("reader files are missing");
                }
                startedByUs = true;
                var start = new ProcessStartInfo();
                start.FileName = python;
                start.Arguments = "-u \"" + script + "\"";
                start.WorkingDirectory = app;
                start.UseShellExecute = false;
                start.CreateNoWindow = true;
                start.EnvironmentVariables["PADDLE_PDX_CACHE_HOME"] = Path.Combine(app, "cache");
                start.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                AddProducerPath(start, app);
                server = Process.Start(start);
                var deadline = DateTime.UtcNow.AddSeconds(180);
                while (DateTime.UtcNow < deadline)
                {
                    if (Healthy()) return;
                    if (server != null && server.HasExited) break;
                    System.Threading.Thread.Sleep(500);
                }
                throw new InvalidOperationException("reader did not become ready");
            }

            static bool Healthy()
            {
                try
                {
                    var request = (HttpWebRequest)WebRequest.Create(Url + "api/health");
                    request.Timeout = 1500;
                    request.ReadWriteTimeout = 1500;
                    using (var response = (HttpWebResponse)request.GetResponse())
                    using (var reader = new StreamReader(response.GetResponseStream()))
                    {
                        var body = reader.ReadToEnd();
                        return body.IndexOf("\"ready\": true", StringComparison.Ordinal) >= 0
                            || body.IndexOf("\"ready\":true", StringComparison.Ordinal) >= 0;
                    }
                }
                catch (Exception)
                {
                    return false;
                }
            }

            static void OpenWindow()
            {
                var edge = @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
                if (!File.Exists(edge))
                {
                    edge = @"C:\Program Files\Microsoft\Edge\Application\msedge.exe";
                }
                if (File.Exists(edge))
                {
                    Process.Start(edge, "--app=" + Url);
                    return;
                }
                Process.Start(Url);
            }

            void StopServer()
            {
                if (!startedByUs) return;
                try
                {
                    if (server != null && !server.HasExited) server.Kill();
                }
                catch (Exception)
                {
                }
            }
        }
    }
}
