package NeuralNetwork.viz;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * Zeichnet den Trainingsverlauf (Loss und RMSLE je Epoche) von FFN und RNN sowie
 * Prognosen beider Netze für ausgewählte Zeitreihen des Testzeitraums.
 */
public class ComparisonPlot {
    
    private static final Color FFN = new Color(31, 119, 180);
    private static final Color RNN = new Color(214, 39, 40);
    private static final Stroke SOLID = new BasicStroke(1.8f);
    private static final Stroke DASHED = new BasicStroke(1.8f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_ROUND, 1f,
            new float[]{ 7f, 5f }, 0f);
    
    /**
     * @param ffnHistory Je Epoche {@code {Trainings-Loss, Trainings-RMSLE, Validierungs-Loss, Validierungs-RMSLE}}.
     * @param rnnHistory Wie {@code ffnHistory}, für das RNN.
     */
    public static void save(
            Path file, String headline, double[][] ffnHistory, double[][] rnnHistory,
            Performance performance, List<Example> examples) throws IOException {
        int width = 1400, top = 70, chartHeight = 330, gap = 60;
        int height = top + (2 + examples.size()) * (chartHeight + gap);
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.setColor(Color.BLACK);
        g.setFont(new Font("Serif", Font.BOLD, 20));
        g.drawString(headline, 80, 40);
        
        double[] epochs = new double[ffnHistory.length];
        for (int i = 0; i < epochs.length; i++)
            epochs[i] = i + 1;
        String[] metric = { "Loss (mittlerer halber quadratischer Fehler)", "RMSLE" };
        for (int m = 0; m < 2; m++) {
            drawChart(g, 80 + m * 680, top, 580, chartHeight, metric[m] + " je Epoche", "Epoche",
                    List.of(new Line("FFN Training", FFN, DASHED, epochs, column(ffnHistory, m)),
                            new Line("FFN Validierung", FFN, SOLID, epochs, column(ffnHistory, m + 2)),
                            new Line("RNN Training", RNN, DASHED, epochs, column(rnnHistory, m)),
                            new Line("RNN Validierung", RNN, SOLID, epochs, column(rnnHistory, m + 2))));
        }
        
        int second = top + chartHeight + gap;
        drawChart(g, 80, second, 580, chartHeight, "Validierungs-RMSLE über der Trainingszeit",
                "Kumulierte Trainingszeit in Sekunden",
                List.of(new Line("FFN", FFN, SOLID, cumulative(performance.ffnEpochSeconds()), column(ffnHistory, 3)),
                        new Line("RNN", RNN, SOLID, cumulative(performance.rnnEpochSeconds()),
                                column(rnnHistory, 3))));
        drawBars(g, 760, second, 580, chartHeight, "Aufwand der Netze (Balkenhöhe relativ zum größeren Wert)",
                performance.bars());
        
        for (int e = 0; e < examples.size(); e++) {
            Example ex = examples.get(e);
            double[] days = new double[ex.actual().length];
            for (int i = 0; i < days.length; i++)
                days[i] = i + 1;
            drawChart(g, 80, top + (e + 2) * (chartHeight + gap), 1260, chartHeight, ex.title(),
                    "Tag im Testzeitraum",
                    List.of(new Line("Beobachtet", Color.DARK_GRAY, SOLID, days, ex.actual()),
                            new Line("FFN", FFN, SOLID, days, ex.ffn()), new Line("RNN", RNN, SOLID, days, ex.rnn())));
        }
        g.dispose();
        ImageIO.write(image, "png", file.toFile());
        System.out.println("Visualisierung gespeichert unter: " + file);
    }
    
    private static double[] column(double[][] rows, int index) {
        double[] result = new double[rows.length];
        for (int i = 0; i < rows.length; i++)
            result[i] = rows[i][index];
        return result;
    }
    
    private static void drawChart(Graphics2D g, int x, int y, int w, int h, String title, String xLabel,
                                  List<Line> lines) {
        double minX = Double.POSITIVE_INFINITY, maxX = Double.NEGATIVE_INFINITY;
        double minY = Double.POSITIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
        for (Line line : lines) {
            for (int i = 0; i < line.x().length; i++) {
                if (!Double.isFinite(line.y()[i]))
                    continue;
                minX = Math.min(minX, line.x()[i]);
                maxX = Math.max(maxX, line.x()[i]);
                minY = Math.min(minY, line.y()[i]);
                maxY = Math.max(maxY, line.y()[i]);
            }
        }
        if (minX > maxX) {
            minX = minY = 0.0;
            maxX = maxY = 1.0;
        }
        if (maxX == minX)
            maxX = minX + 1.0;
        double pad = maxY == minY ? Math.max(Math.abs(maxY), 1.0) * 0.1 : (maxY - minY) * 0.08;
        minY -= pad;
        maxY += pad;
        
        g.setFont(new Font("Serif", Font.BOLD, 15));
        g.setColor(Color.BLACK);
        g.drawString(title, x, y - 10);
        g.setFont(new Font("Serif", Font.PLAIN, 13));
        FontMetrics fm = g.getFontMetrics();
        g.setStroke(new BasicStroke(1f));
        
        double stepY = niceStep((maxY - minY) / 5.0);
        for (double v = Math.ceil(minY / stepY) * stepY; v <= maxY; v += stepY) {
            int py = y + h - (int) Math.round((v - minY) / (maxY - minY) * h);
            g.setColor(new Color(225, 225, 225));
            g.drawLine(x, py, x + w, py);
            g.setColor(Color.BLACK);
            String label = String.format(Locale.ROOT, stepY >= 1.0 ? "%.0f" : stepY >= 0.01 ? "%.3f" : "%.5f",
                    Math.abs(v) < stepY / 2.0 ? 0.0 : v);
            g.drawString(label, x - fm.stringWidth(label) - 6, py + 4);
        }
        double stepX = Math.max(1.0, niceStep((maxX - minX) / 10.0));
        for (double v = Math.ceil(minX / stepX) * stepX; v <= maxX; v += stepX) {
            int px = x + (int) Math.round((v - minX) / (maxX - minX) * w);
            g.drawLine(px, y + h, px, y + h + 4);
            String label = String.format(Locale.ROOT, "%.0f", v);
            g.drawString(label, px - fm.stringWidth(label) / 2, y + h + 18);
        }
        g.drawRect(x, y, w, h);
        g.drawString(xLabel, x + (w - fm.stringWidth(xLabel)) / 2, y + h + 36);
        
        Shape clip = g.getClip();
        g.setClip(x, y, w + 1, h + 1);
        for (Line line : lines) {
            Path2D path = new Path2D.Double();
            boolean open = false;
            int points = 0;
            g.setColor(line.color());
            for (int i = 0; i < line.x().length; i++) {
                if (!Double.isFinite(line.y()[i])) {
                    open = false;
                    continue;
                }
                double px = x + (line.x()[i] - minX) / (maxX - minX) * w;
                double py = y + h - (line.y()[i] - minY) / (maxY - minY) * h;
                if (open)
                    path.lineTo(px, py);
                else
                    path.moveTo(px, py);
                open = true;
                points++;
                if (line.x().length <= 60)
                    g.fill(new java.awt.geom.Ellipse2D.Double(px - 2.5, py - 2.5, 5, 5));
            }
            g.setStroke(line.stroke());
            if (points > 0)
                g.draw(path);
        }
        g.setClip(clip);
        
        int lx = x + w + 6 - 150, ly = y + 8;
        g.setColor(new Color(255, 255, 255, 215));
        g.fillRect(lx - 6, ly - 2, 148, lines.size() * 18 + 6);
        for (Line line : lines) {
            g.setColor(line.color());
            g.setStroke(line.stroke());
            g.drawLine(lx, ly + 8, lx + 28, ly + 8);
            g.setColor(Color.BLACK);
            g.drawString(line.name(), lx + 34, ly + 12);
            ly += 18;
        }
        g.setStroke(new BasicStroke(1f));
    }
    
    private static double[] cumulative(double[] values) {
        double[] result = new double[values.length];
        double sum = 0.0;
        for (int i = 0; i < values.length; i++)
            result[i] = sum += values[i];
        return result;
    }
    
    /**
     * Balkenpaare FFN/RNN je Kennzahl. Da die Kennzahlen verschiedene Einheiten haben,
     * ist jedes Paar auf seinen größeren Wert normiert; die Werte stehen über den Balken.
     */
    private static void drawBars(Graphics2D g, int x, int y, int w, int h, String title, List<Bar> bars) {
        g.setFont(new Font("Serif", Font.BOLD, 15));
        g.setColor(Color.BLACK);
        g.drawString(title, x, y - 10);
        g.setFont(new Font("Serif", Font.PLAIN, 13));
        FontMetrics fm = g.getFontMetrics();
        g.setStroke(new BasicStroke(1f));
        g.drawRect(x, y, w, h);
        
        String[] names = { "FFN", "RNN" };
        Color[] colors = { FFN, RNN };
        for (int m = 0; m < 2; m++) {
            g.setColor(colors[m]);
            g.fillRect(x + 12 + m * 60, y + 10, 12, 12);
            g.setColor(Color.BLACK);
            g.drawString(names[m], x + 28 + m * 60, y + 21);
        }
        
        int group = w / bars.size(), barWidth = group / 4;
        for (int i = 0; i < bars.size(); i++) {
            Bar bar = bars.get(i);
            double[] values = { bar.ffn(), bar.rnn() };
            double max = Math.max(Math.max(bar.ffn(), bar.rnn()), Double.MIN_VALUE);
            for (int m = 0; m < 2; m++) {
                int height = (int) Math.round(values[m] / max * (h - 70));
                int bx = x + i * group + group / 2 + (m == 0 ? -barWidth - 4 : 4);
                g.setColor(colors[m]);
                g.fillRect(bx, y + h - height, barWidth, height);
                g.setColor(Color.BLACK);
                String value = String.format(Locale.ROOT, bar.format(), values[m]);
                g.drawString(value, bx + (barWidth - fm.stringWidth(value)) / 2, y + h - height - 5);
            }
            g.drawString(bar.label(), x + i * group + (group - fm.stringWidth(bar.label())) / 2, y + h + 18);
        }
    }
    
    private static double niceStep(double rough) {
        double magnitude = Math.pow(10, Math.floor(Math.log10(rough)));
        double fraction = rough / magnitude;
        return (fraction <= 1.0 ? 1.0 : fraction <= 2.0 ? 2.0 : fraction <= 5.0 ? 5.0 : 10.0) * magnitude;
    }
    
    /**
     * Beobachtete und prognostizierte Tagesverkäufe einer Reihe im Testzeitraum ({@code NaN} = kein Testfall).
     */
    public record Example(String title, double[] actual, double[] ffn, double[] rnn) {
    }
    
    /**
     * Rechenaufwand beider Netze: Trainingszeit je Epoche in Sekunden sowie weitere Kennzahlen als Balkenpaare.
     */
    public record Performance(double[] ffnEpochSeconds, double[] rnnEpochSeconds, List<Bar> bars) {
    }
    
    /**
     * Eine Kennzahl für beide Netze; {@code format} ist ein {@link String#format}-Muster für den Wert.
     */
    public record Bar(String label, double ffn, double rnn, String format) {
    }
    
    private record Line(String name, Color color, Stroke stroke, double[] x, double[] y) {
    }
}
