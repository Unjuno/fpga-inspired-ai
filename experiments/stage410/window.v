// Registered queue with one issue and one push per clock.
// The downstream consumer always accepts issue. No fall-through.
module window #(parameter D=8)(
    input clk,input reset,input push,input [9:0] item,output ready,
    output issue,output [9:0] picked,input done,input [2:0] retired);
reg [9:0] q[0:D-1];
reg [5:0] busy;
reg [5:0] count;
wire [D-1:0] eligible,advance,choose;
wire [9:0] masked[0:D-1];
genvar k;
generate for(k=0;k<D;k=k+1) begin: entries
    assign eligible[k]=(count>k) && !busy[q[k][2:0]];
    assign advance[k]=|eligible[k:0];
    if(k==0) assign choose[k]=eligible[k];
    else assign choose[k]=eligible[k] && !advance[k-1];
    assign masked[k]=q[k] & {10{choose[k]}};
end endgenerate
reg [9:0] selected;
integer i;
always @* begin
    selected=0;
    for(i=0;i<D;i=i+1) selected=selected | masked[i];
end
assign picked=selected;
assign issue=advance[D-1];
assign ready=count<D || issue;
wire [5:0] tail=count-issue;
always @(posedge clk) begin
    if(reset) begin
        busy<=0;
        count<=0;
    end else begin
        if(done) busy[retired]<=0;
        if(issue) busy[picked[2:0]]<=1;
        count<=tail+(push && ready);
    end
end
generate for(k=0;k<D;k=k+1) begin: compact
    always @(posedge clk) begin
        if(push && ready && tail==k) q[k]<=item;
        else if(k<D-1 && advance[k]) q[k]<=q[(k+1)%D];
    end
end endgenerate
endmodule
